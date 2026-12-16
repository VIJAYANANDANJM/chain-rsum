import {
  ArrowLeft, CheckCircle2, ChevronDown, Layers, Maximize2, MessageSquareText, Minimize2, Search, X,
} from "lucide-react";
import { useEffect, useState } from "react";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import type { QueryRecord, ReplayFrame } from "../lib/graphUtils";
import type { MemoryItem, MemoryView } from "../lib/types";
import { cx } from "../lib/util";
import { ChainGraph } from "./ChainGraph";
import { NodeInspectorPanel, type InspectedNode } from "./NodeInspectorPanel";
import { ReplayBar } from "./ReplayBar";
import { RsumGraph } from "./RsumGraph";
import { Badge, Button } from "./ui";

/**
 * Mode B (Full-Width Compare Trees) & Mode C (Presentation / Cinema Mode).
 * Shares 100% synchronized query, retrieval replay, and node inspection state with Chat mode.
 */
export function CompareWorkspace({
  cinema,
  onBackToChat,
  onToggleCinema,
  memory,
  queryHistory,
  activeQuery,
  onSelectQuery,
  frames,
  frameIdx,
  onFrameIdx,
  playing,
  onTogglePlay,
  onRestart,
  speed,
  onSpeedChange,
  liveStreaming,
  used,
  selectedNode,
  onSelectNode,
}: {
  cinema: boolean;
  onBackToChat: () => void;
  onToggleCinema: () => void;
  memory: MemoryView | null;
  queryHistory: QueryRecord[];
  activeQuery: QueryRecord | null;
  onSelectQuery: (userMsgId: number) => void;
  frames: ReplayFrame[];
  frameIdx: number;
  onFrameIdx: (idx: number) => void;
  playing: boolean;
  onTogglePlay: () => void;
  onRestart: () => void;
  speed: number;
  onSpeedChange: (s: number) => void;
  liveStreaming: boolean;
  used: MemoryItem[];
  selectedNode: InspectedNode | null;
  onSelectNode: (sel: InspectedNode | null) => void;
}) {
  const [sharedSearch, setSharedSearch] = useState("");
  const [showAnswers, setShowAnswers] = useState(false);

  // Escape exits Presentation / Cinema mode cleanly (Part 2 Mode C & Part 14)
  useEffect(() => {
    if (!cinema) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onToggleCinema();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [cinema, onToggleCinema]);

  const activeFrame = frames.length ? frames[Math.min(frameIdx, frames.length - 1)] : null;
  const rsumTokens = activeQuery?.rsumMsg?.retrieval?.tokens ?? null;
  const chainTokens = activeQuery?.chainMsg?.retrieval?.tokens ?? null;
  const savedPct =
    rsumTokens != null && rsumTokens > 0 && chainTokens != null && chainTokens < rsumTokens
      ? Math.round(((rsumTokens - chainTokens) / rsumTokens) * 100)
      : null;

  const topicCount = memory ? Object.keys(memory.chains).filter((k) => memory.chains[k].length > 0).length : 0;
  const rsumVersions = memory?.rsum?.history?.length || (memory?.rsum?.memory && memory.rsum.memory !== "none" ? 1 : 0);
  const retrievedCount = activeFrame?.injected?.size ?? activeFrame?.retrieved.size ?? used.length;

  const selectedChainId =
    selectedNode?.engine === "chainrsum" ? selectedNode.node.node_id : null;
  const selectedRsumVer =
    selectedNode?.engine === "rsum" ? selectedNode.entry.version : null;

  const treesGrid = (
    <div className={cx("grid min-h-0 flex-1 grid-cols-1 gap-4 lg:grid-cols-2", cinema ? "min-h-[260px]" : "min-h-[460px]")}>
      <RsumGraph
        rsum={memory?.rsum ?? null}
        injectedTokens={rsumTokens}
        activeFrame={activeFrame}
        selectedVersion={selectedRsumVer}
        onSelectNode={(entry) => onSelectNode({ engine: "rsum", entry })}
        fitKey={cinema ? "cinema-rsum" : "compare-rsum"}
        externalSearch={sharedSearch}
        className="h-full min-h-[380px]"
      />
      <ChainGraph
        memory={memory}
        activeFrame={activeFrame}
        used={used}
        rootLabel="ChainRsum Memory"
        selectedNodeId={selectedChainId}
        onSelectNode={(sel) => onSelectNode(sel)}
        fitKey={cinema ? "cinema-chain" : "compare-chain"}
        externalSearch={sharedSearch}
        className="h-full min-h-[380px]"
      />
    </div>
  );

  if (cinema) {
    return (
      <div className="fixed inset-0 z-50 flex flex-col bg-[#101319] p-4 text-[#F4F4F5] sm:p-5">
        {/* Cinematic Top Header */}
        <header className="mb-3 flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-[#263243] bg-[#191F2A]/90 px-4 py-2.5 shadow-[var(--shadow-md)] backdrop-blur-md">
          <div className="flex min-w-0 items-center gap-3">
            <span className="inline-flex items-center gap-1.5 rounded-lg bg-[#38BDF8]/15 px-2.5 py-1 text-[11.5px] font-semibold text-[#38BDF8]">
              <Layers className="size-3.5" /> Presentation Mode
            </span>
            {activeQuery && (
              <div className="min-w-0 truncate text-[13px] text-[#F4F4F5]">
                <span className="text-[#929BAA]">Query: </span>“{activeQuery.userMsg.content}”
              </div>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {rsumTokens != null && chainTokens != null && (
              <div className="flex items-center gap-2 rounded-xl border border-[#2C374B] bg-[#101319] px-3 py-1 font-mono text-[11.5px]">
                <span className="text-[#93C5FD]">Rsum {rsumTokens}t</span>
                <span className="text-[#646D7D]">vs</span>
                <span className="text-[#38BDF8]">ChainRsum {chainTokens}t</span>
                {savedPct != null && (
                  <span className="rounded bg-[#34D399]/20 px-1.5 py-0.5 font-semibold text-[#34D399]">
                    -{savedPct}%
                  </span>
                )}
              </div>
            )}

            <Button size="sm" variant="secondary" onClick={onToggleCinema}>
              <Minimize2 className="size-3.5" /> Exit (Esc)
            </Button>
          </div>
        </header>

        {/* Playback Controls */}
        {(frames.length > 0 || queryHistory.length > 0) && (
          <div className="mb-3">
            <ReplayBar
              queryHistory={queryHistory}
              activeUserMsgId={activeQuery?.userMsg.id ?? null}
              onSelectQuery={onSelectQuery}
              frames={frames}
              frameIdx={frameIdx}
              onFrameIdx={onFrameIdx}
              playing={playing}
              onTogglePlay={onTogglePlay}
              onRestart={onRestart}
              speed={speed}
              onSpeedChange={onSpeedChange}
              liveStreaming={liveStreaming}
            />
          </div>
        )}

        {/* Dual Knowledge Graphs */}
        {treesGrid}

        {/* Optional Contextual Node Detail */}
        {selectedNode && (
          <div className="mt-3">
            <NodeInspectorPanel
              selected={selectedNode}
              memory={memory}
              activeFrame={activeFrame}
              used={used}
              onSelectChainNode={(node) => onSelectNode({ engine: "chainrsum", node })}
              onClose={() => onSelectNode(null)}
            />
          </div>
        )}
      </div>
    );
  }

  // Mode B: Full-Width Compare Trees inside preserved app shell
  return (
    <div className="animate-enter flex h-full flex-col gap-3.5 p-4 sm:p-5">
      {/* Mode B Header Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <Button size="sm" variant="secondary" onClick={onBackToChat}>
            <ArrowLeft className="size-3.5" /> Back to chat
          </Button>
          <div>
            <h1 className="font-serif text-[26px] leading-none tracking-[-0.02em] text-fg">
              Architecture Comparison
            </h1>
            <p className="mt-0.5 text-[12px] text-muted">
              Side-by-side memory graphs, independent pan/zoom, and synchronized retrieval replay.
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="flex items-center gap-1.5 rounded-xl border border-line bg-elevated px-2.5 shadow-[var(--shadow-xs)] focus-within:border-accent">
            <Search className="size-3.5 text-muted" />
            <input
              value={sharedSearch}
              onChange={(e) => setSharedSearch(e.target.value)}
              placeholder="Filter both trees…"
              aria-label="Filter both trees"
              className="h-8 w-40 bg-transparent text-[12.5px] text-fg placeholder:text-muted-soft focus:outline-none"
            />
            {sharedSearch && (
              <button
                type="button"
                onClick={() => setSharedSearch("")}
                aria-label="Clear filter"
                className="text-muted hover:text-fg cursor-pointer"
              >
                <X className="size-3" />
              </button>
            )}
          </div>

          <Button size="sm" variant="primary" onClick={onToggleCinema}>
            <Maximize2 className="size-3.5" /> Presentation mode
          </Button>
        </div>
      </div>

      {/* Comparative Telemetry Strip */}
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <div className="rounded-xl border border-line bg-elevated p-3 shadow-[var(--shadow-xs)]">
          <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-[0.04em] text-muted">
            <span className="size-2 rounded-full bg-rsum-line" /> Rsum Context
          </div>
          <div className="mt-1 flex items-baseline gap-1.5">
            <span className="font-mono text-[20px] font-semibold tabular-nums text-fg">
              {rsumTokens != null ? rsumTokens : "—"}
            </span>
            <span className="text-[11.5px] text-muted">tokens injected</span>
          </div>
          <div className="mt-0.5 text-[11px] text-muted">
            {rsumVersions > 1 ? `${rsumVersions - 1} overwritten summary` : `${rsumVersions} global summary`}
          </div>
        </div>

        <div className="rounded-xl border border-accent/35 bg-elevated p-3 shadow-[var(--shadow-xs)]">
          <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-[0.04em] text-accent">
            <span className="size-2 rounded-full bg-accent" /> ChainRsum Context
          </div>
          <div className="mt-1 flex items-baseline gap-2">
            <span className="font-mono text-[20px] font-semibold tabular-nums text-fg">
              {chainTokens != null ? chainTokens : "—"}
            </span>
            <span className="text-[11.5px] text-muted">tokens</span>
            {savedPct != null && <Badge tone="ok">-{savedPct}% saved</Badge>}
          </div>
          <div className="mt-0.5 text-[11px] text-muted">
            {retrievedCount} node{retrievedCount === 1 ? "" : "s"} selected via search
          </div>
        </div>

        <div className="rounded-xl border border-line bg-elevated p-3 shadow-[var(--shadow-xs)]">
          <div className="text-[11px] font-semibold uppercase tracking-[0.04em] text-muted">Preserved Memory</div>
          <div className="mt-1 flex items-baseline gap-1.5">
            <span className="font-mono text-[20px] font-semibold tabular-nums text-fg">
              {memory?.node_count ?? 0}
            </span>
            <span className="text-[11.5px] text-muted">versions across {topicCount} topics</span>
          </div>
          <div className="mt-0.5 text-[11px] text-ok inline-flex items-center gap-1">
            <CheckCircle2 className="size-3" /> Zero history loss
          </div>
        </div>

        <div className="rounded-xl border border-line bg-elevated p-3 shadow-[var(--shadow-xs)]">
          <div className="text-[11px] font-semibold uppercase tracking-[0.04em] text-muted">Response Latency</div>
          <div className="mt-1 flex items-baseline gap-2 font-mono text-[13px] text-fg">
            <span>
              Chain:{" "}
              <strong>
                {activeQuery?.chainMsg?.latency_ms != null
                  ? `${(activeQuery.chainMsg.latency_ms / 1000).toFixed(2)}s`
                  : "—"}
              </strong>
            </span>
            <span className="text-muted">·</span>
            <span>
              Rsum:{" "}
              <strong>
                {activeQuery?.rsumMsg?.latency_ms != null
                  ? `${(activeQuery.rsumMsg.latency_ms / 1000).toFixed(2)}s`
                  : "—"}
              </strong>
            </span>
          </div>
          <div className="mt-1 text-[11px] text-muted">
            {activeQuery ? `Active query #${queryHistory.findIndex((q) => q.userMsg.id === activeQuery.userMsg.id) + 1}` : "No query selected"}
          </div>
        </div>
      </div>

      {/* Synchronized Query History & Retrieval Playback */}
      {(frames.length > 0 || queryHistory.length > 0) && (
        <ReplayBar
          queryHistory={queryHistory}
          activeUserMsgId={activeQuery?.userMsg.id ?? null}
          onSelectQuery={onSelectQuery}
          frames={frames}
          frameIdx={frameIdx}
          onFrameIdx={onFrameIdx}
          playing={playing}
          onTogglePlay={onTogglePlay}
          onRestart={onRestart}
          speed={speed}
          onSpeedChange={onSpeedChange}
          liveStreaming={liveStreaming}
        />
      )}

      {/* Dual Independent Spatial Knowledge Graphs */}
      {treesGrid}

      {/* Contextual Node Inspector */}
      {selectedNode && (
        <NodeInspectorPanel
          selected={selectedNode}
          memory={memory}
          activeFrame={activeFrame}
          used={used}
          onSelectChainNode={(node) => onSelectNode({ engine: "chainrsum", node })}
          onClose={() => onSelectNode(null)}
        />
      )}

      {/* Collapsible Reply Comparison Strip */}
      {activeQuery && (activeQuery.rsumMsg || activeQuery.chainMsg) && (
        <div className="rounded-2xl border border-line bg-elevated shadow-[var(--shadow-xs)]">
          <button
            type="button"
            onClick={() => setShowAnswers((s) => !s)}
            className="flex w-full items-center justify-between px-4 py-2.5 text-left text-[12.5px] font-medium text-fg cursor-pointer"
          >
            <span className="flex items-center gap-2">
              <MessageSquareText className="size-4 text-accent" />
              Compare generated responses for “{activeQuery.userMsg.content.slice(0, 70)}”
            </span>
            <ChevronDown className={cx("size-4 text-muted transition-transform", showAnswers && "rotate-180")} />
          </button>
          {showAnswers && (
            <div className="grid grid-cols-1 gap-4 border-t border-line p-4 md:grid-cols-2">
              <div>
                <div className="mb-1.5 flex items-center gap-2 text-[11.5px] font-semibold text-rsum-line">
                  <span className="size-2 rounded-full bg-rsum-line" /> Rsum Response
                </div>
                <div className="prose prose-xs prose-chat max-h-56 max-w-none overflow-y-auto scroll-thin rounded-xl border border-line bg-bg/60 p-3 text-[12.5px]">
                  <Markdown remarkPlugins={[remarkGfm]}>
                    {activeQuery.rsumMsg?.content || "No Rsum reply recorded for this query."}
                  </Markdown>
                </div>
              </div>
              <div>
                <div className="mb-1.5 flex items-center gap-2 text-[11.5px] font-semibold text-accent">
                  <span className="size-2 rounded-full bg-accent" /> ChainRsum Response
                </div>
                <div className="prose prose-xs prose-chat max-h-56 max-w-none overflow-y-auto scroll-thin rounded-xl border border-line bg-bg/60 p-3 text-[12.5px]">
                  <Markdown remarkPlugins={[remarkGfm]}>
                    {activeQuery.chainMsg?.content || "No ChainRsum reply recorded for this query."}
                  </Markdown>
                </div>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

