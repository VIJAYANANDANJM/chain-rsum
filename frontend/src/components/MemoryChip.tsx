import { Brain, ChevronDown } from "lucide-react";
import { useState } from "react";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import type { Message } from "../lib/types";
import { cx } from "../lib/util";

const ROLE_LABEL: Record<string, string> = {
  anchor: "most similar", newest: "current version", neighbour: "expanded", shared: "shared link",
};

/** Collapsible "Memory used" chip under an assistant reply. */
export function MemoryChip({ msg, showIds }: { msg: Message; showIds: boolean }) {
  const [open, setOpen] = useState(false);
  const r = msg.retrieval;
  if (!r) return null;
  const isRsum = msg.engine === "rsum";
  const nodes = r.items.filter((i) => i.node_id);
  const expansions = nodes.filter((i) => i.role === "neighbour" || i.role === "shared").length;

  let summary: string;
  if (isRsum) summary = `Whole Rsum memory · ${r.tokens} tokens`;
  else if (msg.engine === "context_only") summary = `All past sessions · ${r.tokens} tokens`;
  else if (!nodes.length)
    summary = msg.trace?.some((e) => e.type === "stop_reason" && e.reason === "no_memory")
      ? "No memory saved yet" : "No memory needed";
  else summary = `${nodes.length} ${nodes.length === 1 ? "memory" : "memories"} · ` +
    nodes.map((n) => `${n.category} v${n.version}`).join(", ") +
    (expansions ? ` · ${expansions} expansion${expansions > 1 ? "s" : ""}` : "");

  const hasDetail = isRsum ? !!r.items[0]?.text : nodes.length > 0;
  return (
    <div className="mt-2">
      <button onClick={() => hasDetail && setOpen(!open)} disabled={!hasDetail}
        className={cx("inline-flex items-center gap-1.5 rounded-md border border-line px-2 py-0.5 text-[12px] text-muted",
          hasDetail && "hover:bg-panel-2 cursor-pointer")}>
        <Brain className="size-3.5" />
        <span>{summary}</span>
        {hasDetail && <ChevronDown className={cx("size-3 transition-transform", open && "rotate-180")} />}
      </button>
      {open && (
        <div className="mt-2 space-y-1.5">
          {isRsum ? (
            <div className="prose prose-chat max-w-none rounded-lg border border-rsum-line/40 bg-rsum px-3 py-2 text-[12.5px] [&_p]:my-1 [&_li]:my-0 [&_ol]:my-1 [&_ul]:my-1">
              <Markdown remarkPlugins={[remarkGfm]}>{r.items[0]?.text ?? ""}</Markdown>
            </div>
          ) : nodes.map((n) => (
            <div key={n.node_id} className="rounded-lg border border-line bg-panel px-3 py-2 text-[12.5px]">
              <div className="mb-0.5 flex items-center gap-2 text-[11px] text-muted">
                <span className="font-medium text-fg">{n.category} v{n.version}</span>
                {showIds && <span>session {String(n.session_id)}</span>}
                {n.role && <span className="text-accent">{ROLE_LABEL[n.role] ?? n.role}</span>}
              </div>
              {n.text}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
