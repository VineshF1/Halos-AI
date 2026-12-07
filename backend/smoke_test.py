"""Live smoke test: real LLM + DB through the HTTP layer.

    python smoke_test.py

Not part of the pytest suite because it calls paid/external services.
"""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from app import app

client = TestClient(app)


def show(label: str, ok: bool, detail: str) -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {label}: {detail}")


def main() -> None:
    r = client.post("/api/v1/chat", json={"message": "What is the Drag Reduction System?"})
    body = r.json()
    show("chat/trivia", r.status_code == 200 and body["route"] == "trivia" and bool(body["sources"]),
         f"{r.status_code} route={body.get('route')} sources={len(body.get('sources', []))} "
         f"latency={body.get('latency_ms')}ms")
    print("        ", body.get("reply", "")[:150])

    r = client.post("/api/v1/chat", json={"message": "Who won the 2026 Abu Dhabi Grand Prix?"})
    body = r.json()
    show("chat/stats", r.status_code == 200 and body["route"] == "stats",
         f"{r.status_code} route={body.get('route')} latency={body.get('latency_ms')}ms")
    print("        ", body.get("reply", "")[:150])

    events: list[str] = []
    with client.stream("POST", "/api/v1/chat/stream",
                       json={"message": "Why is Monaco considered a special race?"}) as resp:
        for line in resp.iter_lines():
            if line.startswith("data:"):
                events.append(line[5:].strip())
    kinds = [json.loads(e)["type"] for e in events if e]
    deltas = "".join(json.loads(e)["text"] for e in events
                     if e and json.loads(e)["type"] == "delta")
    show("chat/stream", "sources" in kinds and "delta" in kinds and "done" in kinds and bool(deltas),
         f"events={len(events)} kinds={sorted(set(kinds))} chars={len(deltas)}")

    request_id = body.get("request_id", "smoketest")
    r = client.post("/api/v1/feedback", json={
        "request_id": request_id, "rating": "up",
        "question": "Who won the 2026 Abu Dhabi Grand Prix?",
        "answer": body.get("reply", "")[:200], "route": "stats",
    })
    show("feedback", r.status_code == 200, f"{r.status_code} {r.text[:80]}")

    r = client.get("/metrics")
    lines = [ln for ln in r.text.splitlines() if ln.startswith("halos_") and "{" in ln]
    show("metrics", r.status_code == 200 and bool(lines), f"{len(lines)} labelled series")
    for line in lines[:6]:
        print("        ", line)


if __name__ == "__main__":
    main()
