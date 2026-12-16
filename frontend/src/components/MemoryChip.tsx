import { Brain, ChevronDown } from "lucide-react";
import { useState } from "react";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import type { Message } from "../lib/types";
import { cx } from "../lib/util";
import { Badge } from "./ui";

const ROLE_LABEL: Record<string, string> = {
  anchor: "most similar",
  newest: "current version",
  neighbour: "expanded",
  shared: "shared link",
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
  if (isRsum) summary = `Whole Rsum summary · ${r.tokens} tok`;
  else if (msg.engine === "context_only") summary = `All past sessions · ${r.tokens} tok`;
  else if (!nodes.length) {
    summary = msg.trace?.some((e) => e.type === "stop_reason" && e.reason === "no_memory")
      ? "No memory saved yet"
      : "No memory needed";
  } else {
    summary =
      `${nodes.length} ${nodes.length === 1 ? "memory" : "memories"} · ` +
      nodes.map((n) => `${n.category} v${n.version}`).join(", ") +
      (expansions ? ` · ${expansions} expansion${expansions > 1 ? "s" : ""}` : "");
  }

  const hasDetail = isRsum ? !!r.items[0]?.text : nodes.length > 0;
  return (
    <div className="mt-2.5">
      <button
        type="button"
        onClick={(e) => {
          e.stopPropagation();
          if (hasDetail) setOpen(!open);
        }}
        disabled={!hasDetail}
        className={cx(
          "inline-flex items-center gap-1.5 rounded-full border border-line bg-panel/80 px-2.5 py-1 text-[11.5px] font-medium text-muted transition-colors",
          hasDetail && "hover:border-line-strong hover:bg-elevated hover:text-fg cursor-pointer",
        )}
      >
        <Brain className={cx("size-3.5", isRsum ? "text-rsum-line" : nodes.length ? "text-accent" : "text-muted-soft")} />
        <span>{summary}</span>
        {hasDetail && <ChevronDown className={cx("size-3 transition-transform duration-150", open && "rotate-180")} />}
      </button>

      {open && (
        <div className="animate-enter mt-2 space-y-2" onClick={(e) => e.stopPropagation()}>
          {isRsum ? (
            <div className="prose prose-xs prose-chat max-w-none rounded-xl border border-rsum-line/35 bg-rsum px-3.5 py-2.5 text-[12.5px] [&_p]:my-1 [&_li]:my-0 [&_ol]:my-1 [&_ul]:my-1">
              <Markdown remarkPlugins={[remarkGfm]}>{r.items[0]?.text ?? ""}</Markdown>
            </div>
          ) : (
            nodes.map((n) => (
              <div
                key={n.node_id}
                className="rounded-xl border border-line bg-panel/75 px-3 py-2.5 text-[12.5px] shadow-[var(--shadow-xs)]"
              >
                <div className="mb-1 flex flex-wrap items-center gap-1.5 text-[11px] text-muted">
                  <span className="font-semibold text-fg">
                    {n.category} v{n.version}
                  </span>
                  {showIds && <span className="font-mono text-[10.5px]">· s{String(n.session_id)}</span>}
                  {n.role && (
                    <Badge tone={n.role === "newest" ? "ok" : n.role === "anchor" ? "accent" : "warn"}>
                      {ROLE_LABEL[n.role] ?? n.role}
                    </Badge>
                  )}
                </div>
                <p className="leading-relaxed text-fg">{n.text}</p>
              </div>
            ))
          )}
        </div>
      )}
    </div>
  );
}
