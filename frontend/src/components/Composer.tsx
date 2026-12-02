import { ArrowUp, Square } from "lucide-react";
import { useEffect, useRef, useState, type ReactNode } from "react";
import { cx } from "../lib/util";

/** Message box with the model picker (and Lab controls) in its top bar. */
export function Composer({ onSend, onStop, busy, toolbar, suggestions, placeholder }: {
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
    <div className="mx-auto w-full max-w-3xl px-4 pb-4">
      {suggestions && suggestions.length > 0 && (
        <div className="mb-2 flex flex-wrap gap-2">
          {suggestions.map((s) => (
            <button key={s} onClick={() => send(s)} disabled={busy}
              className="rounded-full border border-line px-3 py-1 text-[13px] text-muted hover:bg-panel-2 hover:text-fg cursor-pointer">
              {s}
            </button>
          ))}
        </div>
      )}
      <div className="rounded-2xl border border-line bg-bg focus-within:border-muted transition-colors">
        <div className="flex flex-wrap items-center gap-1 px-2 pt-1.5">{toolbar}</div>
        <div className="flex items-end gap-2 px-3 pb-2.5 pt-1">
          <textarea ref={ref} rows={1} value={text} onChange={(e) => setText(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) { e.preventDefault(); send(); }
            }}
            placeholder={placeholder} aria-label="Message"
            className="max-h-56 min-h-[28px] flex-1 resize-none bg-transparent py-1 text-[14px] leading-relaxed placeholder:text-muted focus:outline-none" />
          <button onClick={() => (busy ? onStop() : send())} disabled={!busy && !text.trim()}
            aria-label={busy ? "Stop" : "Send"}
            className={cx("flex size-8 shrink-0 items-center justify-center rounded-full transition-opacity cursor-pointer",
              "bg-fg text-bg disabled:opacity-25 disabled:cursor-not-allowed")}>
            {busy ? <Square className="size-3.5 fill-current" /> : <ArrowUp className="size-4" />}
          </button>
        </div>
      </div>
      <p className="mt-1.5 text-center text-[11px] text-muted">
        Replies can be wrong. Memory is saved from your chats; manage it any time.
      </p>
    </div>
  );
}
