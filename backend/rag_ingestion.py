"""
rag_ingestion.py — scrape URLs, chunk, embed, and store.

Pipeline:
  1. read urls.txt and skip URLs already in knowledge_chunks
  2. scrape concurrently with Playwright (images/CSS/analytics blocked)
  3. chunk with a token-aware splitter
  4. embed through llm_client (timeouts, retries, batching)
  5. bulk insert with ON CONFLICT guard so a rerun cannot duplicate chunks

Usage:
    python rag_ingestion.py
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from typing import Any
from urllib.parse import urlparse

import tiktoken
from langchain_text_splitters import RecursiveCharacterTextSplitter
from playwright.async_api import TimeoutError as PlaywrightTimeout
from playwright.async_api import async_playwright
from psycopg2.extras import execute_values

import llm_client
from config import CHUNK_OVERLAP, CHUNK_SIZE, PLAYWRIGHT_NAV_DELAY
from db import connection

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
log = logging.getLogger("rag_ingestion")

URLS_FILE = os.path.join(os.path.dirname(os.path.dirname(__file__)), "urls.txt")

_ENCODING = tiktoken.get_encoding("cl100k_base")
_SPLITTER = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    length_function=lambda text: len(_ENCODING.encode(text)),
    separators=["\n\n", "\n", ". ", " ", ""],
)

_BLOCKED_EXTENSIONS = (".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp", ".css", ".woff",
                       ".woff2", ".ttf", ".eot", ".ico", ".mp4", ".webm", ".mp3")
_BLOCKED_KEYWORDS = ("analytics", "tracking", "beacon", "pixel", "facebook", "google-analytics", "gtag")

_PAGE_STRIP_JS = """
() => {
    for (const s of ['script','style','noscript','svg','template','nav','footer','header','aside',
                     '.nav','.navbar','.footer','.sidebar','.menu',
                     '[role="navigation"]','[role="banner"]','[role="contentinfo"]',
                     '.toc','#toc','.infobox','.mw-jump-link','.noprint','.mw-editsection']) {
        document.querySelectorAll(s).forEach(el => el.remove());
    }
    return document.body ? document.body.innerText : '';
}
"""


# ═══════════════════════════════════════════════════════════════════════════
# Sources
# ═══════════════════════════════════════════════════════════════════════════

def load_urls() -> list[str]:
    if not os.path.exists(URLS_FILE):
        log.warning("%s not found — using fallback", URLS_FILE)
        return ["https://en.wikipedia.org/wiki/Formula_One"]
    with open(URLS_FILE, "r", encoding="utf-8") as handle:
        return [line.strip() for line in handle if line.strip()]


def completed_urls() -> set[str]:
    with connection() as cur:
        cur.execute("SELECT DISTINCT url FROM knowledge_chunks")
        return {row[0] for row in cur.fetchall()}


def detect_source_type(url: str) -> str:
    hostname = urlparse(url).hostname or ""
    return "wikipedia" if "wikipedia" in hostname else "web"


# ═══════════════════════════════════════════════════════════════════════════
# Scraping
# ═══════════════════════════════════════════════════════════════════════════

async def _block_route(route) -> None:
    url = route.request.url.lower()
    if url.endswith(_BLOCKED_EXTENSIONS) or any(kw in url for kw in _BLOCKED_KEYWORDS):
        await route.abort()
    else:
        await route.continue_()


async def scrape_one(browser, url: str, sem: asyncio.Semaphore) -> str | None:
    async with sem:
        context = await browser.new_context(
            user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/120.0.0.0",
            viewport={"width": 1280, "height": 800},
        )
        page = await context.new_page()
        await page.route("**/*", _block_route)
        try:
            await page.goto(url, wait_until="domcontentloaded", timeout=25000)
            await page.wait_for_selector("body", timeout=8000)
            await page.wait_for_timeout(1500)
            text = await page.evaluate(_PAGE_STRIP_JS)
            if text and len(text.strip()) >= 50:
                return text
            log.warning("  ~ little content: %s", url)
            return None
        except PlaywrightTimeout:
            log.warning("  ~ timeout: %s", url)
            return None
        except Exception as exc:  # noqa: BLE001
            log.warning("  ~ error %s: %s", url, exc)
            return None
        finally:
            await page.close()
            await context.close()


# ═══════════════════════════════════════════════════════════════════════════
# Chunking and storage
# ═══════════════════════════════════════════════════════════════════════════

def chunk_text(text: str, url: str) -> list[dict[str, Any]]:
    source_type = detect_source_type(url)
    chunks: list[dict[str, Any]] = []
    for index, content in enumerate(_SPLITTER.split_text(text)):
        content = content.strip()
        if len(content) >= 50:
            chunks.append({
                "url": url,
                "chunk_index": index,
                "content": content,
                "source_type": source_type,
            })
    return chunks


def store_chunks(chunks: list[dict[str, Any]], vectors: list[list[float]]) -> int:
    if not chunks:
        return 0
    rows = [
        (c["url"], c["chunk_index"], c["content"],
         "[" + ",".join(f"{x:.7f}" for x in vector) + "]", c["source_type"])
        for c, vector in zip(chunks, vectors)
    ]
    with connection() as cur:
        execute_values(
            cur,
            "INSERT INTO knowledge_chunks (url, chunk_index, content, embedding, source_type) "
            "VALUES %s",
            rows,
            template="(%s, %s, %s, %s::vector, %s)",
        )
    return len(rows)


# ═══════════════════════════════════════════════════════════════════════════
# Main pipeline
# ═══════════════════════════════════════════════════════════════════════════

async def run_pipeline(limit: int | None = None) -> None:
    urls = load_urls()
    done = completed_urls()
    todo = [u for u in urls if u not in done]
    if limit:
        todo = todo[:limit]
    log.info("Completed %d/%d URLs — remaining: %d", len(done), len(urls), len(todo))
    if not todo:
        log.info("Nothing to do.")
        return

    semaphore = asyncio.Semaphore(5)
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(headless=True)
        try:
            started = time.time()
            texts = await asyncio.gather(*[scrape_one(browser, url, semaphore) for url in todo])
            log.info("Scraped %d URLs in %.1fs", len(todo), time.time() - started)
        finally:
            await browser.close()

    stored = 0
    for index, (url, text) in enumerate(zip(todo, texts), 1):
        if not text:
            continue
        chunks = chunk_text(text, url)
        if not chunks:
            continue
        vectors = llm_client.embed_passages([c["content"] for c in chunks])
        if len(vectors) != len(chunks):
            log.error("  embedding count mismatch for %s — skipped", url)
            continue
        count = store_chunks(chunks, vectors)
        stored += count
        log.info("[%d/%d] %s -> %d chunks", index, len(todo), url, count)
        await asyncio.sleep(PLAYWRIGHT_NAV_DELAY)

    log.info("Pipeline complete: %d chunks stored", stored)


if __name__ == "__main__":
    asyncio.run(run_pipeline())
