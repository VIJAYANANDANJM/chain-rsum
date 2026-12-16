import { ArrowRight, Ban, CheckCircle2, Clock, Link2, Sparkles, X } from "lucide-react";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { categoryColor, formatTimestamp, type ReplayFrame } from "../lib/graphUtils";
import type { MemoryItem, MemoryView, Node } from "../lib/types";
import { cx } from "../lib/util";
import type { SelectedGraphNode } from "./ChainGraph";
import type { RsumNodeData } from "./RsumGraph";
import { Badge } from "./ui";

export type InspectedNode = SelectedGraphNode | { engine: "rsum"; entry: RsumNodeData };

/**
 * Contextual, non-blocking node inspector panel docked beside/below the graph stage (Part 8).
 */
export function NodeInspectorPanel({
  selected,
  memory,
  activeFrame,
  used = [],
  onSelectChainNode,
  onOpenChat,
  onClose,
}: {
  selected: InspectedNode;
  memory: MemoryView | null;
  activeFrame: ReplayFrame | null;
  used?: MemoryItem[];
  onSelectChainNode: (node: Node) => void;
  onOpenChat?: (chatId: number) => void;
  onClose: () => void;
}) {
  const usedMap = new Map(used.filter((u) => u.node_id).map((u) => [u.node_id!, u.role ?? ""]));

  if (selected.engine === "rsum") {
    const e = selected.entry;
    return (
      <div className="animate-enter rounded-2xl border border-line bg-elevated p-4 shadow-[var(--shadow-md)]">
        <div className="flex flex-wrap items-center gap-2 border-b border-line pb-2.5">
          <span className="size-2.5 rounded-full bg-rsum-line" />
          <span className="font-semibold text-fg">
            Rsum Global Buffer · <span className="font-mono">M{e.version}</span>
          </span>
          <span className="font-mono text-[11px] text-muted">session {e.session_id}</span>
          {e.current ? (
            <Badge tone="rsum" className="font-mono">
              Active · 100% injected ({e.tokens} tok)
            </Badge>
          ) : (
            <Badge tone="danger">Overwritten & unreachable</Badge>
          )}
          <button
            type="button"
            onClick={onClose}
            aria-label="Close inspector"
            className="ml-auto rounded-lg p-1 text-muted hover:bg-panel-2 hover:text-fg cursor-pointer"
          >
            <X className="size-4" />
          </button>
        </div>

        <div className="mt-3 grid grid-cols-1 gap-3 md:grid-cols-[minmax(0,1fr)_240px]">
          <div className="prose prose-xs prose-chat max-h-44 max-w-none overflow-y-auto scroll-thin rounded-xl border border-line bg-bg/60 p-3 text-[12.5px] [&_p]:my-1 [&_li]:my-0">
            <Markdown remarkPlugins={[remarkGfm]}>{e.memory}</Markdown>
          </div>
          <div className="space-y-2 rounded-xl border border-line bg-panel/60 p-3 text-[12px]">
            <div className="text-[10.5px] font-semibold uppercase tracking-[0.05em] text-muted">
              Retrieval Diagnostics
            </div>
            <div className="flex items-center gap-1.5 text-fg">
              {e.current ? <CheckCircle2 className="size-3.5 text-rsum-line" /> : <Ban className="size-3.5 text-danger" />}
              <span>{e.current ? "Injected verbatim on every reply" : "Overwritten when next session ran"}</span>
            </div>
            <div className="text-[11.5px] text-muted">
              Token footprint: <span className="font-mono font-medium text-fg">{e.tokens} tokens</span>
            </div>
          </div>
        </div>
      </div>
    );
  }

  if (selected.engine === "chainrsum_cat") {
    const col = categoryColor(selected.name);
    const catSelected = activeFrame?.selectedCats?.has(selected.name);
    return (
      <div className="animate-enter rounded-2xl border border-line bg-elevated p-4 shadow-[var(--shadow-md)]">
        <div className="flex items-center gap-2">
          <span className="size-2.5 rounded-full" style={{ backgroundColor: col.hex }} />
          <span className="font-semibold text-fg">{selected.name}</span>
          <Badge tone="neutral" className="font-mono">
            {selected.count} version{selected.count > 1 ? "s" : ""}
          </Badge>
          {catSelected && <Badge tone="accent">Selected by P_sel</Badge>}
          <button
            type="button"
            onClick={onClose}
            aria-label="Close inspector"
            className="ml-auto rounded-lg p-1 text-muted hover:bg-panel-2 hover:text-fg cursor-pointer"
          >
            <X className="size-4" />
          </button>
        </div>
        <p className="mt-2 text-[13px] leading-relaxed text-muted">
          {selected.desc || "Category chain storing chronological summary versions for this topic."}
        </p>
      </div>
    );
  }

  const n = selected.node;
  const col = categoryColor(n.category);
  const chain = memory?.chains[n.category] ?? [];
  const idx = chain.findIndex((x) => x.node_id === n.node_id);
  const parentNode = idx > 0 ? chain[idx - 1] : null;
  const childNode = idx >= 0 && idx < chain.length - 1 ? chain[idx + 1] : null;
  const isCurrent = idx === chain.length - 1;

  const allNodesMap = new Map<string, Node>();
  if (memory) {
    for (const ch of Object.values(memory.chains)) {
      for (const x of ch) allNodesMap.set(x.node_id, x);
    }
  }

  const sim = activeFrame?.allScores.get(n.node_id);
  const skipReason = activeFrame?.skipped.get(n.node_id);
  const role = activeFrame
    ? activeFrame.anchors.has(n.node_id)
      ? "anchor"
      : activeFrame.newestNodes.has(n.node_id)
        ? "newest"
        : activeFrame.expandedVia.get(n.node_id) ?? (activeFrame.injected?.has(n.node_id) ? "injected" : "")
    : usedMap.get(n.node_id) ?? "";

  const chatMatch = /^c(\d+)\./.exec(String(n.session_id));
  const chatId = chatMatch ? Number(chatMatch[1]) : null;

  return (
    <div className="animate-enter rounded-2xl border border-line bg-elevated p-4 shadow-[var(--shadow-md)]">
      <div className="flex flex-wrap items-center gap-2 border-b border-line pb-2.5">
        <span className="size-2.5 rounded-full" style={{ backgroundColor: col.hex }} />
        <span className="font-semibold text-fg">
          {n.category} · <span className="font-mono">v{n.version}</span>
        </span>
        <span className="font-mono text-[11px] text-muted">session {String(n.session_id)}</span>
        <Badge tone={isCurrent ? "ok" : "warn"}>{isCurrent ? "Current version" : "Historical version"}</Badge>
        {role === "anchor" && <Badge tone="accent">Anchor (most similar)</Badge>}
        {role === "newest" && <Badge tone="ok">Newest start</Badge>}
        {role === "neighbour" && <Badge tone="ok">Expanded (P_nbr)</Badge>}
        {role === "shared" && <Badge tone="warn">Shared jump</Badge>}
        {role === "injected" && <Badge tone="accent">Injected</Badge>}
        {skipReason && <Badge tone="danger">Skipped</Badge>}

        <button
          type="button"
          onClick={onClose}
          aria-label="Close inspector"
          className="ml-auto rounded-lg p-1 text-muted hover:bg-panel-2 hover:text-fg cursor-pointer"
        >
          <X className="size-4" />
        </button>
      </div>

      <div className="mt-3 grid grid-cols-1 gap-3.5 md:grid-cols-[minmax(0,1fr)_270px]">
        <div className="space-y-2.5">
          <div className="max-h-40 overflow-y-auto scroll-thin rounded-xl border border-line bg-bg/60 p-3 text-[13px] leading-relaxed text-fg">
            {n.text}
          </div>
          {n.delta && n.delta !== "initial version" && (
            <div className="flex items-start gap-2 rounded-xl border border-line/70 bg-panel/60 px-3 py-2 text-[12px] text-muted">
              <Sparkles className="mt-0.5 size-3.5 shrink-0 text-accent" />
              <span>
                <strong className="text-fg">Delta:</strong> {n.delta}
              </span>
            </div>
          )}
          {skipReason && (
            <div className="rounded-xl border border-danger/25 bg-danger-soft px-3 py-2 text-[12px] text-danger">
              <strong>P_nbr skip reason:</strong> {skipReason}
            </div>
          )}
        </div>

        <div className="space-y-2.5 rounded-xl border border-line bg-panel/60 p-3 text-[12px]">
          <div className="text-[10.5px] font-semibold uppercase tracking-[0.05em] text-muted">Node Metadata</div>

          {sim !== undefined && (
            <div className="flex items-center justify-between">
              <span className="text-muted">Cosine relevance</span>
              <span className="font-mono font-semibold text-accent">{sim.toFixed(4)}</span>
            </div>
          )}

          {n.created_at && (
            <div className="flex items-center justify-between gap-2">
              <span className="flex items-center gap-1 text-muted">
                <Clock className="size-3" /> Saved
              </span>
              <span className="font-mono text-[11px] text-fg">{formatTimestamp(n.created_at)}</span>
            </div>
          )}

          {(parentNode || childNode) && (
            <div className="space-y-1 border-t border-line/70 pt-2">
              <div className="text-[10.5px] font-medium text-muted">Chain lineage</div>
              <div className="flex flex-wrap gap-1.5">
                {parentNode && (
                  <button
                    type="button"
                    onClick={() => onSelectChainNode(parentNode)}
                    className="inline-flex items-center gap-1 rounded-lg border border-line bg-elevated px-2 py-1 font-mono text-[11px] text-fg hover:border-accent cursor-pointer"
                  >
                    ← Prev (v{parentNode.version})
                  </button>
                )}
                {childNode && (
                  <button
                    type="button"
                    onClick={() => onSelectChainNode(childNode)}
                    className="inline-flex items-center gap-1 rounded-lg border border-line bg-elevated px-2 py-1 font-mono text-[11px] text-fg hover:border-accent cursor-pointer"
                  >
                    Next (v{childNode.version}) →
                  </button>
                )}
              </div>
            </div>
          )}

          {n.shared_with.length > 0 && (
            <div className="space-y-1 border-t border-line/70 pt-2">
              <div className="flex items-center gap-1 text-[10.5px] font-medium text-muted">
                <Link2 className="size-3 text-warn" /> Related nodes
              </div>
              <div className="flex flex-wrap gap-1">
                {n.shared_with.map((sid) => {
                  const target = allNodesMap.get(sid);
                  return (
                    <button
                      key={sid}
                      type="button"
                      disabled={!target}
                      onClick={() => target && onSelectChainNode(target)}
                      className={cx(
                        "rounded-md border border-line bg-elevated px-2 py-0.5 font-mono text-[10.5px]",
                        target ? "text-fg hover:border-accent cursor-pointer" : "text-muted opacity-60",
                      )}
                    >
                      {sid.replace("#", " v")}
                    </button>
                  );
                })}
              </div>
            </div>
          )}

          {chatId != null && onOpenChat && (
            <button
              type="button"
              onClick={() => onOpenChat(chatId)}
              className="mt-1 inline-flex w-full items-center justify-center gap-1 rounded-lg border border-line bg-elevated py-1.5 text-[11.5px] font-medium text-accent hover:border-accent cursor-pointer"
            >
              Open source chat <ArrowRight className="size-3" />
            </button>
          )}
        </div>
      </div>
    </div>
  );
}

