import { AlertCircle } from "lucide-react";
import { useEffect, useRef } from "react";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import type { Message, Mode, TraceEvent } from "../lib/types";
import { cx, engineLabel } from "../lib/util";
import { MemoryChip } from "./MemoryChip";

export interface PendingReply {
  text: string;
  trace: TraceEvent[];
  error?: string;
  daily?: boolean;
}

interface Exchange {
  user: Message;
  replies: Message[];
}

function exchanges(messages: Message[]): Exchange[] {
  const out: Exchange[] = [];
  const byId = new Map<number, Exchange>();
  for (const m of messages) {
    if (m.role === "user") {
      const ex = { user: m, replies: [] };
      out.push(ex);
      byId.set(m.id, ex);
    } else {
      const ex = (m.reply_to != null && byId.get(m.reply_to)) || out[out.length - 1];
      ex?.replies.push(m);
    }
  }
  return out;
}

function Reply({
  msg,
  pending,
  engine,
  showEngine,
  multi,
  mode,
  selected,
  onSelect,
}: {
  msg?: Message;
  pending?: PendingReply;
  engine: string;
  showEngine: boolean;
  multi: boolean;
  mode: Mode;
  selected: boolean;
  onSelect?: () => void;
}) {
  const text = msg?.content ?? pending?.text ?? "";
  const error = msg?.error ?? pending?.error;
  const streaming = !!pending && !error;
  const selectable = mode === "lab" && !!onSelect;
  const isRsum = engine.startsWith("rsum");
  const tokens = msg?.retrieval?.tokens;

  return (
    <div
      onClick={selectable ? onSelect : undefined}
      className={cx(
        "min-w-0 transition-all duration-150",
        multi
          ? "flex flex-col rounded-2xl border bg-elevated p-4 shadow-[var(--shadow-sm)]"
          : selectable
            ? "rounded-2xl p-3.5 -m-3.5"
            : "",
        selectable && "cursor-pointer",
        multi && selected && "border-accent/60 ring-2 ring-accent/20 shadow-[var(--shadow-md)]",
        multi && !selected && "border-line hover:border-line-strong",
        !multi && selectable && (selected ? "bg-accent-soft/45 ring-1 ring-accent/25" : "hover:bg-panel/80"),
      )}
    >
      {showEngine && (
        <div
          className={cx(
            "mb-2.5 flex items-center justify-between gap-2 text-[12px]",
            multi && "border-b border-line pb-2",
          )}
        >
          <div className="flex items-center gap-2 font-medium text-fg">
            <span
              className={cx(
                "size-2 rounded-full",
                isRsum ? "bg-rsum-line" : "bg-ours-line",
              )}
            />
            <span>{engineLabel(engine)}</span>
          </div>
          <div className="flex items-center gap-1.5">
            {tokens != null && (
              <span
                className={cx(
                  "rounded-md px-1.5 py-0.5 font-mono text-[10.5px] font-medium tabular-nums",
                  isRsum ? "bg-rsum text-rsum-line" : "bg-accent-soft text-accent",
                )}
              >
                {tokens} tok
              </span>
            )}
            {selected && (
              <span className="rounded-md bg-panel-2 px-1.5 py-0.5 text-[10px] font-medium text-muted">
                inspecting
              </span>
            )}
          </div>
        </div>
      )}

      {error ? (
        <div className="flex items-start gap-2.5 rounded-xl border border-danger/25 bg-danger-soft px-3.5 py-2.5 text-[13px] text-danger">
          <AlertCircle className="mt-0.5 size-4 shrink-0" />
          <span>
            {pending?.daily || /daily quota/i.test(error)
              ? "This model has reached its daily free limit. Choose another model below."
              : error}
          </span>
        </div>
      ) : (
        <div
          className={cx(
            "prose prose-sm prose-chat max-w-none leading-[1.65]",
            streaming && !text && "caret",
            streaming && text && "[&>*:last-child]:caret",
          )}
        >
          {text ? (
            <Markdown remarkPlugins={[remarkGfm]}>{text}</Markdown>
          ) : (
            streaming && <span className="text-[13px] text-muted">{thinkingLabel(pending!.trace)}</span>
          )}
        </div>
      )}

      {msg && !msg.error && msg.engine !== "preset" && (
        <div className="mt-auto pt-1">
          <MemoryChip msg={msg} showIds={mode === "lab"} />
        </div>
      )}
    </div>
  );
}

function thinkingLabel(trace: TraceEvent[]): string {
  const last = trace[trace.length - 1]?.type;
  return (
    (
      {
        categories_selected: "Selecting relevant topics…",
        anchor: "Finding closest memory anchors…",
        sufficiency: "Checking if retrieved memory is enough…",
        expand: "Checking older & newer versions…",
        memory_injected: "Drafting reply…",
      } as Record<string, string>
    )[last ?? ""] ?? "Thinking…"
  );
}

export function Conversation({
  messages,
  pending,
  pendingUser,
  mode,
  selectedId,
  onSelect,
  empty,
}: {
  messages: Message[];
  pending: Record<string, PendingReply> | null;
  pendingUser: string | null;
  mode: Mode;
  selectedId: number | null;
  onSelect: (id: number) => void;
  empty: React.ReactNode;
}) {
  const end = useRef<HTMLDivElement>(null);
  const pendingText = pending ? Object.values(pending).map((p) => p.text.length).join() : "";

  useEffect(() => {
    end.current?.scrollIntoView({ block: "end" });
  }, [messages.length, pendingText, pendingUser]);

  const exs = exchanges(messages);
  if (!exs.length && !pendingUser) return <>{empty}</>;
  const lastIdx = exs.length - 1;

  return (
    <div className="mx-auto w-full max-w-3xl px-4 py-7 sm:px-6">
      {exs.map((ex, i) => {
        const isLast = i === lastIdx && !pendingUser;
        const live = isLast && pending ? pending : null;
        const engines = [...new Set([...ex.replies.map((r) => r.engine ?? ""), ...Object.keys(live ?? {})])];
        const multi = engines.filter((e) => e !== "preset").length > 1;
        return (
          <div key={ex.user.id} className="animate-enter mb-8">
            <UserBubble text={ex.user.content} />
            <div className={cx("mt-4", multi ? "grid grid-cols-1 gap-4 md:grid-cols-2" : "")}>
              {engines.map((eng) => {
                const msg = ex.replies.find((r) => (r.engine ?? "") === eng);
                return (
                  <Reply
                    key={eng}
                    engine={eng}
                    msg={msg}
                    pending={msg ? undefined : live?.[eng]}
                    showEngine={mode === "lab" && eng !== "preset"}
                    multi={multi}
                    mode={mode}
                    selected={!!msg && msg.id === selectedId}
                    onSelect={msg && msg.engine?.startsWith("chainrsum") ? () => onSelect(msg.id) : undefined}
                  />
                );
              })}
            </div>
          </div>
        );
      })}
      {pendingUser && (
        <div className="animate-enter mb-8">
          <UserBubble text={pendingUser} />
          <div className="mt-4 text-[13px] text-muted caret">Preparing</div>
        </div>
      )}
      <div ref={end} />
    </div>
  );
}

function UserBubble({ text }: { text: string }) {
  return (
    <div className="flex justify-end">
      <div className="max-w-[85%] rounded-2xl rounded-br-sm border border-line bg-panel px-4 py-2.5 text-[14px] leading-relaxed text-fg shadow-[var(--shadow-xs)] whitespace-pre-wrap">
        {text}
      </div>
    </div>
  );
}
