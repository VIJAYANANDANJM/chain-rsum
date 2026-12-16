import { ArrowUp, Square } from "lucide-react";
import { useEffect, useRef, useState, type ReactNode } from "react";
import { cx } from "../lib/util";

/** Elevated Claude-style composer with docked model/engine toolbar. */
export function Composer({
  onSend,
  onStop,
  busy,
  toolbar,
  suggestions,
  placeholder,
}: {
  onSend: (text: string) => void;
  onStop: () => void;
  busy: boolean;
  toolbar: ReactNode;
  suggestions?: string[];
  placeholder: string;
}) {
  const [text, setText] = useState("");
  const ref = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 220)}px`;
  }, [text]);

  function send(t = text) {
    if (!t.trim() || busy) return;
    onSend(t.trim());
    setText("");
  }

  return (
    <div className="mx-auto w-full max-w-3xl px-4 pb-4 pt-2">
      {suggestions && suggestions.length > 0 && (
        <div className="mb-2.5 flex flex-wrap gap-2">
          {suggestions.map((s) => (
            <button
              key={s}
              onClick={() => send(s)}
              disabled={busy}
              className="rounded-full border border-line bg-elevated px-3.5 py-1.5 text-[12.5px] font-medium text-muted shadow-[var(--shadow-xs)] transition-all duration-150 hover:-translate-y-0.5 hover:border-line-strong hover:text-fg disabled:opacity-45 cursor-pointer"
            >
              {s}
            </button>
          ))}
        </div>
      )}

      <div className="rounded-2xl border border-line bg-elevated shadow-[var(--shadow-md)] transition-all duration-200 focus-within:border-line-strong focus-within:shadow-[var(--shadow-lg)]">
        <div className="px-4 pt-3.5 pb-1">
          <textarea
            ref={ref}
            rows={1}
            value={text}
            onChange={(e) => setText(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
                e.preventDefault();
                send();
              }
            }}
            placeholder={placeholder}
            aria-label="Message"
            className="max-h-56 min-h-[28px] w-full resize-none bg-transparent text-[14px] leading-relaxed text-fg placeholder:text-muted-soft focus:outline-none"
          />
        </div>

        <div className="flex flex-wrap items-center justify-between gap-2 px-2.5 pb-2.5 pt-1">
          <div className="flex flex-wrap items-center gap-1">{toolbar}</div>
          <button
            onClick={() => (busy ? onStop() : send())}
            disabled={!busy && !text.trim()}
            aria-label={busy ? "Stop" : "Send"}
            className={cx(
              "flex size-8 shrink-0 items-center justify-center rounded-xl transition-all duration-150 cursor-pointer",
              busy
                ? "bg-fg text-bg shadow-[var(--shadow-xs)] hover:opacity-90"
                : "bg-accent text-accent-fg shadow-[var(--shadow-xs)] hover:bg-accent-hover active:scale-95",
              "disabled:bg-panel-2 disabled:text-muted-soft disabled:shadow-none disabled:cursor-not-allowed",
            )}
          >
            {busy ? <Square className="size-3.5 fill-current" /> : <ArrowUp className="size-4" />}
          </button>
        </div>
      </div>

      <p className="mt-2 text-center text-[11px] text-muted-soft">
        ChainRsum can make mistakes. Memory is learned from conversations and can be inspected or deleted anytime.
      </p>
    </div>
  );
}
