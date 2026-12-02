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

function Reply({ msg, pending, engine, showEngine, mode, selected, onSelect }: {
  msg?: Message; pending?: PendingReply; engine: string; showEngine: boolean; mode: Mode;
  selected: boolean; onSelect?: () => void;
}) {
  const text = msg?.content ?? pending?.text ?? "";
  const error = msg?.error ?? pending?.error;
  const streaming = !!pending && !error;
  const selectable = mode === "lab" && !!onSelect;
  return (
    <div onClick={selectable ? onSelect : undefined}
      className={cx("min-w-0 rounded-xl", selectable && "cursor-pointer p-3 -m-3 transition-colors",
        selectable && (selected ? "bg-accent-soft/60" : "hover:bg-panel"))}>
      {showEngine && (
        <div className="mb-1.5 flex items-center gap-2 text-[12px] font-medium">
          <span className={cx("size-2 rounded-full", engine.startsWith("rsum") ? "bg-rsum-line" : "bg-ours-line")} />
          {engineLabel(engine)}
          {msg?.usage && (msg.usage.total_calls ?? 0) > 0 && msg.usage.cached_calls === msg.usage.total_calls && (
            <span className="rounded-md bg-panel-2 px-1.5 py-0.5 text-[10.5px] font-normal text-muted"
              title="All model calls for this reply came from the response cache">from cache</span>
          )}
        </div>
      )}
      {error ? (
        <div className="flex items-start gap-2 rounded-lg border border-line bg-panel px-3 py-2 text-[13px] text-danger">
          <AlertCircle className="mt-0.5 size-4 shrink-0" />
          <span>
            {(pending?.daily || /daily quota/i.test(error))
              ? "This model has reached its daily free limit. Choose another model above the message box."
              : /Cached replay/i.test(error)
                ? "Not in the replay cache yet. Turn Cached replay off to ask the model."
                : error}
          </span>
        </div>
      ) : (
        <div className={cx("prose prose-sm prose-chat max-w-none leading-relaxed", streaming && !text && "caret",
          streaming && text && "[&>*:last-child]:caret")}>
          {text ? <Markdown remarkPlugins={[remarkGfm]}>{text}</Markdown>
            : streaming && <span className="text-[13px] text-muted">{thinkingLabel(pending!.trace)}</span>}
        </div>
      )}
      {msg && !msg.error && msg.engine !== "preset" && <MemoryChip msg={msg} showIds={mode === "lab"} />}
    </div>
  );
}

function thinkingLabel(trace: TraceEvent[]): string {
  const last = trace[trace.length - 1]?.type;
  return ({ categories_selected: "Choosing memory…", anchor: "Finding the closest memory…",
    sufficiency: "Checking if memory is enough…", expand: "Looking at older/newer versions…",
    memory_injected: "Writing…" } as Record<string, string>)[last ?? ""] ?? "Thinking…";
}

export function Conversation({ messages, pending, pendingUser, mode, selectedId, onSelect, empty }: {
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
  useEffect(() => { end.current?.scrollIntoView({ block: "end" }); }, [messages.length, pendingText, pendingUser]);

  const exs = exchanges(messages);
  if (!exs.length && !pendingUser) return <>{empty}</>;
  const lastIdx = exs.length - 1;

  return (
    <div className="mx-auto w-full max-w-3xl px-4 py-6">
      {exs.map((ex, i) => {
        const isLast = i === lastIdx && !pendingUser;
        const live = isLast && pending ? pending : null;
        const engines = [...new Set([...ex.replies.map((r) => r.engine ?? ""), ...Object.keys(live ?? {})])];
        const multi = engines.filter((e) => e !== "preset").length > 1;
        return (
          <div key={ex.user.id} className="mb-8">
            <UserBubble text={ex.user.content} />
            <div className={cx("mt-4", multi ? "grid grid-cols-1 gap-6 @3xl:grid-cols-2" : "")}>
              {engines.map((eng) => {
                const msg = ex.replies.find((r) => (r.engine ?? "") === eng);
                return (
                  <Reply key={eng} engine={eng} msg={msg} pending={msg ? undefined : live?.[eng]}
                    showEngine={mode === "lab" && eng !== "preset"} mode={mode}
                    selected={!!msg && msg.id === selectedId}
                    onSelect={msg && msg.engine?.startsWith("chainrsum") ? () => onSelect(msg.id) : undefined} />
                );
              })}
            </div>
          </div>
        );
      })}
      {pendingUser && (
        <div className="mb-8">
          <UserBubble text={pendingUser} />
          <div className="mt-4 text-[13px] text-muted caret">Sending</div>
        </div>
      )}
      <div ref={end} />
    </div>
  );
}

function UserBubble({ text }: { text: string }) {
  return (
    <div className="flex justify-end">
      <div className="max-w-[85%] rounded-2xl bg-panel-2 px-4 py-2.5 text-[14px] leading-relaxed whitespace-pre-wrap">
        {text}
      </div>
    </div>
  );
}
