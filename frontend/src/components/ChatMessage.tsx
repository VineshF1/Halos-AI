import { useState } from "react";
import type { Message, Source } from "../types";
import { cn } from "@/lib/utils";

interface Props {
  message: Message;
  onFeedback?: (message: Message, rating: "up" | "down") => void;
}

function sourceTitle(source: Source): string {
  try {
    const slug = decodeURIComponent(source.url.split("/wiki/")[1] ?? source.url);
    return slug.replace(/_/g, " ");
  } catch {
    return source.url;
  }
}

export default function ChatMessage({ message, onFeedback }: Props) {
  const [rated, setRated] = useState<"up" | "down" | null>(null);
  const isUser = message.role === "user";
  // The typing indicator covers the empty placeholder; don't also draw a bubble.
  if (message.streaming && !message.content) return null;
  const showFooter =
    !isUser &&
    !message.streaming &&
    (!!message.sources?.length || (!!message.requestId && !!onFeedback));

  function rate(rating: "up" | "down") {
    if (rated || !onFeedback) return;
    setRated(rating);
    onFeedback(message, rating);
  }

  return (
    <div className={cn("flex", isUser ? "justify-end" : "justify-start")}>
      <div
        className={cn(
          "max-w-[75%] px-4 py-2.5 leading-relaxed text-f1-text shadow-sm",
          isUser
            ? "rounded-2xl rounded-br-none bg-black border border-f1-border/40"
            : "rounded-2xl rounded-bl-none bg-black border border-f1-border/40",
          message.failed && "border-f1-red/40",
        )}
      >
        <p className="whitespace-pre-wrap break-words">
          {message.content}
          {message.streaming && (
            <span className="ml-1 inline-block h-3.5 w-1.5 translate-y-0.5 animate-pulse bg-f1-text/70" />
          )}
        </p>

        {showFooter && (
          <div className="mt-3 border-t border-f1-border/60 pt-2">
            {!!message.sources?.length && (
              <ul className="flex flex-col gap-1">
                {message.sources.map((source) => (
                  <li key={`${source.id}-${source.n}`}>
                    <a
                      href={source.url}
                      target="_blank"
                      rel="noreferrer"
                      className="text-[11px] text-f1-muted transition-colors hover:text-f1-text"
                      title={`relevance ${source.score}`}
                    >
                      <span className="text-f1-red">[{source.n}]</span> {sourceTitle(source)}
                    </a>
                  </li>
                ))}
              </ul>
            )}

            {message.requestId && onFeedback && (
              <div className="mt-2 flex items-center gap-1">
                <button
                  onClick={() => rate("up")}
                  disabled={rated !== null}
                  className={cn(
                    "flex h-6 w-6 items-center justify-center rounded transition-colors",
                    rated === "up" ? "text-green-400" : "text-f1-muted hover:text-green-400",
                    rated !== null && rated !== "up" && "opacity-30",
                  )}
                  title="Helpful"
                  aria-label="Helpful"
                >
                  <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="currentColor" className="h-3.5 w-3.5">
                    <path d="M7.493 18.5c-.425 0-.82-.236-.975-.632A7.48 7.48 0 0 1 6 15.125c0-1.75.599-3.358 1.602-4.634.151-.192.373-.309.6-.397.473-.183.89-.514 1.212-.924a9.042 9.042 0 0 1 2.861-2.4c.723-.384 1.35-.956 1.653-1.715a4.498 4.498 0 0 0 .322-1.672V2.75A.75.75 0 0 1 15 2a2.25 2.25 0 0 1 2.25 2.25c0 1.152-.26 2.243-.723 3.218-.266.558.107 1.282.725 1.282h3.126c1.026 0 1.945.694 2.054 1.715.045.422.068.85.068 1.285a11.95 11.95 0 0 1-2.649 7.521c-.388.482-.987.729-1.605.729H14.23c-.483 0-.964-.078-1.423-.23l-3.114-1.04a4.501 4.501 0 0 0-1.423-.23h-.777Z" />
                    <path d="M2.331 10.977a11.969 11.969 0 0 0-.831 4.398c0 .532.242 1.023.646 1.36.401.336.955.455 1.46.281.494-.17.822-.66.848-1.18.036-.75.136-1.487.298-2.199.073-.32-.05-.654-.306-.871a2.25 2.25 0 0 1-.704-1.789Z" />
                  </svg>
                </button>
                <button
                  onClick={() => rate("down")}
                  disabled={rated !== null}
                  className={cn(
                    "flex h-6 w-6 items-center justify-center rounded transition-colors",
                    rated === "down" ? "text-f1-red" : "text-f1-muted hover:text-f1-red",
                    rated !== null && rated !== "down" && "opacity-30",
                  )}
                  title="Not helpful"
                  aria-label="Not helpful"
                >
                  <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="currentColor" className="h-3.5 w-3.5">
                    <path d="M16.507 5.5c.425 0 .82.236.975.632A7.48 7.48 0 0 1 18 8.875c0 1.75-.599 3.358-1.602 4.634-.151.192-.373.309-.6.397-.473.183-.89.514-1.212.924a9.042 9.042 0 0 1-2.861 2.4c-.723.384-1.35.956-1.653 1.715a4.498 4.498 0 0 0-.322 1.672v.633A.75.75 0 0 1 9 22a2.25 2.25 0 0 1-2.25-2.25c0-1.152.26-2.243.723-3.218.266-.558-.107-1.282-.725-1.282H3.622c-1.026 0-1.945-.694-2.054-1.715A12.137 12.137 0 0 1 1.5 12.25c0-2.848.992-5.464 2.649-7.521.388-.482.987-.729 1.605-.729H9.77c.483 0 .964.078 1.423.23l3.114 1.04a4.5 4.5 0 0 0 1.423.23h.777Z" />
                    <path d="M21.669 13.023a11.969 11.969 0 0 1 .831 4.398c0 .532-.242 1.023-.646 1.36-.401.336-.955.455-1.46.281-.494-.17-.822-.66-.848-1.18a11.95 11.95 0 0 0-.298-2.199c-.073-.32.05-.654.306-.871a2.25 2.25 0 0 0 .704-1.789Z" />
                  </svg>
                </button>
                {rated && (
                  <span className="ml-1 text-[10px] text-f1-muted">thanks</span>
                )}
              </div>
            )}
          </div>
        )}

        {message.route && !message.streaming && (
          <span className="mt-2 block text-[10px] uppercase tracking-wide text-f1-muted/50">
            {message.route === "stats" ? "statistics pipeline" : "retrieval pipeline"}
          </span>
        )}
      </div>
    </div>
  );
}
