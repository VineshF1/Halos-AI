import type { ChatResponse, Message, StreamEvent } from "./types";

/**
 * Relative base URL so all fetch calls go through the Vercel proxy.
 * `frontend/vercel.json` rewrites /api/v1/* to the Render backend.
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

/** Wake the Render backend; the proxy holds the connection through a cold start. */
export async function wakeUpBackend(): Promise<boolean> {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 45000);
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

async function postChat(
  path: string,
  message: string,
  history: Message[],
  signal?: AbortSignal,
): Promise<Response> {
  const resp = await fetch(`${BASE_URL}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      message,
      history: history.map(({ role, content }) => ({ role, content })),
    }),
    signal,
  });
  if (!resp.ok) {
    const text = await resp.text().catch(() => "Unknown error");
    throw new ApiError(`Request failed (${resp.status}): ${text}`, resp.status);
  }
  return resp;
}

/** Non-streaming request. */
export async function sendMessage(
  message: string,
  history: Message[],
  signal?: AbortSignal,
): Promise<ChatResponse> {
  const resp = await postChat("/chat", message, history, signal);
  return (await resp.json()) as ChatResponse;
}

type StreamHandlers = {
  onMeta?: (route: string, requestId: string | null) => void;
  onSources?: (event: Extract<StreamEvent, { type: "sources" }>["sources"]) => void;
  onDelta?: (text: string) => void;
};

/**
 * Consume the SSE endpoint. Each event is a single `data: {...}` line, and
 * events are separated by a blank line.
 */
export async function streamMessage(
  message: string,
  history: Message[],
  handlers: StreamHandlers,
  signal?: AbortSignal,
): Promise<void> {
  const resp = await postChat("/chat/stream", message, history, signal);
  if (!resp.body) {
    throw new ApiError("Streaming not supported by this browser");
  }

  const reader = resp.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  const handleEvent = (chunk: string) => {
    const line = chunk.trim();
    if (!line.startsWith("data:")) return;
    const payload = line.slice(5).trim();
    if (!payload || payload === "[DONE]") return;

    let event: StreamEvent;
    try {
      event = JSON.parse(payload) as StreamEvent;
    } catch {
      return;
    }

    if (event.type === "meta") handlers.onMeta?.(event.route, event.request_id ?? null);
    else if (event.type === "sources") handlers.onSources?.(event.sources);
    else if (event.type === "delta") handlers.onDelta?.(event.text);
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const chunks = buffer.split("\n\n");
    buffer = chunks.pop() ?? "";

    for (const chunk of chunks) handleEvent(chunk);
  }

  // Flush an event that arrived without the trailing blank line.
  if (buffer.trim()) handleEvent(buffer);
}

export async function sendFeedback(payload: {
  request_id: string;
  rating: "up" | "down";
  question: string;
  answer: string;
  route: string;
}): Promise<void> {
  const resp = await fetch(`${BASE_URL}/feedback`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) {
    throw new ApiError(`Feedback failed (${resp.status})`, resp.status);
  }
}
