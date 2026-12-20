// src/components/ChatComposer.tsx
import { useEffect, useRef, useState } from "react";

type ChatComposerProps = {
  isSending: boolean;
  onSend: (message: string) => void;
  className?: string;
};

const TEXTAREA_MIN_HEIGHT = 40;
const TEXTAREA_MAX_HEIGHT = 200;

export function ChatComposer({
  isSending,
  onSend,
  className,
}: ChatComposerProps) {
  const [value, setValue] = useState("");
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  // Auto-grow the textarea to fit its content, up to a capped height beyond
  // which it scrolls internally instead of pushing the rest of the layout.
  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(Math.max(el.scrollHeight, TEXTAREA_MIN_HEIGHT), TEXTAREA_MAX_HEIGHT)}px`;
  }, [value]);

  const handleSend = () => {
    const trimmed = value.trim();
    if (!trimmed) return;
    onSend(trimmed);
    setValue("");
  };

  return (
    <div className={`panel rounded-xl p-4 ${className ?? ""}`}>
      <div className="flex flex-col gap-3">
        <div className="relative">
          <textarea
            ref={textareaRef}
            className="max-h-[200px] min-h-[40px] w-full resize-none rounded-xl border border-sand-strong/70 bg-card px-4 py-2 pr-12 text-sm text-ink shadow-sm outline-none transition focus:border-ember/50 focus:ring-2 focus:ring-ember/20 overflow-x-hidden"
            placeholder="Ask Pneuma-Seeker..."
            rows={1}
            value={value}
            onChange={(event) => setValue(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === "Enter" && !event.shiftKey) {
                event.preventDefault();
                if (!isSending) handleSend();
              }
            }}
          />
          <button
            type="button"
            className="cursor-pointer absolute bottom-2 right-2 inline-flex h-7 w-7 items-center justify-center rounded-full bg-ember text-white shadow-sm transition hover:brightness-95 disabled:cursor-not-allowed disabled:opacity-60"
            onClick={handleSend}
            disabled={isSending || !value.trim()}
            aria-label={isSending ? "Thinking" : "Send"}
            title={isSending ? "Thinking" : "Send"}
          >
            <svg
              viewBox="0 0 20 20"
              className="h-3.5 w-3.5"
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
              strokeLinecap="round"
              strokeLinejoin="round"
              aria-hidden="true"
            >
              <path d="M10 16V6" />
              <path d="M5 10l5-5 5 5" />
            </svg>
          </button>
        </div>
      </div>
    </div>
  );
}
