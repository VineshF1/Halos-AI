export interface Source {
  n: number;
  id: number;
  url: string;
  chunk_index: number;
  score: number;
}

export interface Message {
  role: "user" | "assistant";
  content: string;
  id: string;
  sources?: Source[];
  route?: string;
  requestId?: string;
  streaming?: boolean;
  failed?: boolean;
}

export interface ChatResponse {
  reply: string;
  route: string;
  sources: Source[];
  request_id: string | null;
  latency_ms: number;
  refused: boolean;
}

export type StreamEvent =
  | { type: "meta"; route: string; request_id?: string | null; fallback?: boolean }
  | { type: "sources"; sources: Source[] }
  | { type: "delta"; text: string }
  | { type: "done" };
