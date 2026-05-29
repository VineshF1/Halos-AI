import type { Message, ChatResponse } from "./types";

/**
 * Relative base URL so all fetch calls go through Vercel proxy.
 * Vercel rewrites /api/v1/* to https://halos-ai.onrender.com/api/v1/*
 * This avoids CORS issues and handles Render cold-start (~30s wake).
 */
const BASE_URL = "/api/v1";

export class ApiError extends Error {
  constructor(
    message: string,
    public status?: number,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

/**
 * Wake up the Render backend by hitting the health endpoint.
 * The request goes through Vercel's proxy which holds the connection
 * open while Render cold-starts (~30s), then returns the response.
 */
export async function wakeUpBackend(): Promise<boolean> {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 45000); // 45s for cold start
  try {
    const resp = await fetch(`${BASE_URL}/health`, {
      method: "GET",
      signal: controller.signal,
    });
    return resp.ok;
  } catch {
    return false;
  } finally {
    clearTimeout(timeout);
  }
}

export async function sendMessage(
  message: string,
  history: Message[],
  signal?: AbortSignal,
): Promise<ChatResponse> {
  const resp = await fetch(`${BASE_URL}/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message, history }),
    signal,
  });

  if (!resp.ok) {
    const text = await resp.text().catch(() => "Unknown error");
    throw new ApiError(
      `Request failed (${resp.status}): ${text}`,
      resp.status,
    );
  }

  return resp.json() as Promise<ChatResponse>;
}
