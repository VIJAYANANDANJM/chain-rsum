import {
  ArrowRight, Check, CornerDownRight, GitFork, Link2, Maximize2, Scissors, X,
} from "lucide-react";
import { useRef, useState } from "react";
import type { QueryRecord, ReplayFrame } from "../lib/graphUtils";
import type { MemoryItem, MemoryView, TraceDetail, TraceEvent } from "../lib/types";
import { cx } from "../lib/util";
import { ChainGraph } from "./ChainGraph";
import { StatsView, WritesView } from "./InspectorTabs";
import { NodeInspectorPanel, type InspectedNode } from "./NodeInspectorPanel";
import { ReplayBar } from "./ReplayBar";
import { RsumGraph } from "./RsumGraph";
import { Badge, Button, IconButton } from "./ui";

type InspectorTab = "tree" | "rsum" | "trace" | "writes" | "stats";

/**
 * Mode A Right-Hand Retrieval Inspector with Draggable Resize Handle (360px to 75% workspace),
 * Compact Tree Preview / Balanced Dual View, Retrieval Replay, and Prominent "Open Compare Trees" CTA.
 */
export function Inspector({
  width,
  onResizeWidth,
  dualMode,
  onOpenCompareTrees,
  onOpenCinema,
  onCloseMobile,
  memory,
  queryHistory,
  activeQuery,
  onSelectQuery,
  trace,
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
  title,
  selectedNode,
  onSelectNode,
  profileId = null,
  writeRefreshKey = 0,
}: {
  width: number;
  onResizeWidth: (w: number) => void;
  dualMode: boolean;
  onOpenCompareTrees: () => void;
  onOpenCinema: () => void;
  onCloseMobile?: () => void;
  memory: MemoryView | null;
  queryHistory: QueryRecord[];
  activeQuery: QueryRecord | null;
  onSelectQuery: (userMsgId: number) => void;
  trace: TraceEvent[];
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
  title: string;
  selectedNode: InspectedNode | null;
  onSelectNode: (sel: InspectedNode | null) => void;
  profileId?: string | null;
  writeRefreshKey?: number;
}) {
  const [tab, setTab] = useState<InspectorTab>("tree");
  const [dragging, setDragging] = useState(false);
  const dragStartRef = useRef<{ x: number; startW: number } | null>(null);

  const activeFrame = frames.length ? frames[Math.min(frameIdx, frames.length - 1)] : null;
  const rsumTokens = activeQuery?.rsumMsg?.retrieval?.tokens ?? null;
  const chainTokens = activeQuery?.chainMsg?.retrieval?.tokens ?? null;
  const savedPct =
    rsumTokens != null && rsumTokens > 0 && chainTokens != null && chainTokens < rsumTokens
      ? Math.round(((rsumTokens - chainTokens) / rsumTokens) * 100)
      : null;

  const selectedChainId = selectedNode?.engine === "chainrsum" ? selectedNode.node.node_id : null;
  const selectedRsumVer = selectedNode?.engine === "rsum" ? selectedNode.entry.version : null;

  function onHandleDown(e: React.PointerEvent) {
    e.preventDefault();
    dragStartRef.current = { x: e.clientX, startW: width };
    setDragging(true);
    (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
  }

  function onHandleMove(e: React.PointerEvent) {
    const d = dragStartRef.current;
    if (!d) return;
    const dx = d.x - e.clientX;
    const maxW = Math.max(420, Math.floor(window.innerWidth * 0.72));
    const minChatPreserve = Math.max(360, window.innerWidth - 360);
    const next = Math.max(360, Math.min(maxW, minChatPreserve, d.startW + dx));
    onResizeWidth(next);
  }

  function onHandleUp(e: React.PointerEvent) {
    if (dragStartRef.current) {
      try {
        (e.currentTarget as HTMLElement).releasePointerCapture(e.pointerId);
      } catch {
        /* ignore */
      }
    }
    dragStartRef.current = null;
    setDragging(false);
  }

  return (
    <aside
      style={{ "--inspector-w": `${width}px` } as React.CSSProperties}
      className={cx(
        "fixed inset-y-0 right-0 z-40 flex h-full w-full max-w-[95vw] shrink-0 flex-col border-l border-line bg-panel shadow-[var(--shadow-lg)] lg:static lg:w-[var(--inspector-w)] lg:max-w-none lg:shadow-none",
        !dragging && "transition-[width] duration-200 ease-out",
      )}
    >
      {/* Draggable Resize Handle (Desktop) */}
      <div
        role="separator"
        aria-orientation="vertical"
        aria-label="Resize retrieval inspector"
        onPointerDown={onHandleDown}
        onPointerMove={onHandleMove}
        onPointerUp={onHandleUp}
        onPointerCancel={onHandleUp}
        title="Drag to resize inspector"
        className={cx(
          "absolute -left-1.5 top-0 bottom-0 z-30 hidden w-3 cursor-col-resize items-center justify-center lg:flex group touch-none",
        )}
      >
        <div
          className={cx(
            "h-12 w-1 rounded-full transition-colors",
            dragging ? "bg-accent" : "bg-transparent group-hover:bg-border-strong",
          )}
        />
      </div>

      {/* Header + Prominent Open Compare Trees CTA */}
      <div className="flex items-center justify-between gap-2 border-b border-line px-3.5 py-2.5">
        <div role="tablist" aria-label="Inspector" className="flex flex-wrap items-center gap-1">
          {(
            [
              ["tree", dualMode ? "Both trees" : "Tree"],
              ...(!dualMode ? ([["rsum", "Rsum"]] as const) : []),
              ["trace", "Trace"],
              ["writes", "Writes"],
              ["stats", "Stats"],
            ] as const
          ).map(([id, label]) => (
            <button
              key={id}
              role="tab"
              aria-selected={tab === id}
              onClick={() => setTab(id)}
              className={cx(
                "rounded-lg px-2 py-1 text-[12px] font-medium transition-colors cursor-pointer whitespace-nowrap",
                tab === id
                  ? "bg-elevated text-fg shadow-[var(--shadow-xs)]"
                  : "text-muted hover:bg-panel-2/70 hover:text-fg",
              )}
            >
              {label}
            </button>
          ))}
        </div>

        <div className="flex items-center gap-1.5">
          <Button
            size="sm"
            variant="primary"
            onClick={onOpenCompareTrees}
            className="h-7.5 px-2.5 text-[11.5px]"
          >
            <GitFork className="size-3" />
            <span>Compare Trees</span>
          </Button>
          <IconButton label="Presentation mode" onClick={onOpenCinema} className="size-7.5">
            <Maximize2 className="size-3.5" />
          </IconButton>
          {onCloseMobile && (
            <IconButton label="Close inspector" onClick={onCloseMobile} className="size-7.5 lg:hidden">
              <X className="size-4" />
            </IconButton>
          )}
        </div>
      </div>

      <div className="flex flex-1 flex-col gap-3 overflow-y-auto scroll-thin p-3.5">
        {/* Compact Retrieval Status Strip */}
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-line bg-elevated px-3 py-2 text-[12px] shadow-[var(--shadow-xs)]">
          <div className="min-w-0 flex-1">
            <div className="truncate font-medium text-fg">
              {liveStreaming ? "Running retrieval…" : title || "Ready to inspect memory"}
            </div>
            <div className="mt-0.5 flex flex-wrap items-center gap-2 font-mono text-[10.5px] text-muted">
              {chainTokens != null && <span className="text-accent">Chain: {chainTokens}t</span>}
              {rsumTokens != null && <span className="text-rsum-line">Rsum: {rsumTokens}t</span>}
              {savedPct != null && <Badge tone="ok">-{savedPct}%</Badge>}
            </div>
          </div>
        </div>

        {/* Replay & Query History */}
        {(frames.length > 0 || queryHistory.length > 0) && (tab === "tree" || tab === "rsum") && (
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
            compact={!dualMode}
          />
        )}

        {tab === "trace" ? (
          <TraceView trace={trace} title={title} onOpenTree={onOpenCompareTrees} />
        ) : tab === "writes" ? (
          <WritesView profileId={profileId} refreshKey={writeRefreshKey} />
        ) : tab === "stats" ? (
          <StatsView profileId={profileId} refreshKey={writeRefreshKey} />
        ) : tab === "rsum" ? (
          <div className="flex min-h-[380px] flex-1 flex-col gap-3">
            <RsumGraph
              rsum={memory?.rsum ?? null}
              injectedTokens={rsumTokens}
              activeFrame={activeFrame}
              selectedVersion={selectedRsumVer}
              onSelectNode={(entry) => onSelectNode({ engine: "rsum", entry })}
              fitKey={`insp-rsum-${width}`}
              onPresentation={onOpenCinema}
              className="min-h-[360px] flex-1"
            />
          </div>
        ) : dualMode ? (
          <div className="grid min-h-[400px] flex-1 grid-cols-1 gap-3 xl:grid-cols-2">
            <RsumGraph
              rsum={memory?.rsum ?? null}
              injectedTokens={rsumTokens}
              activeFrame={activeFrame}
              selectedVersion={selectedRsumVer}
              onSelectNode={(entry) => onSelectNode({ engine: "rsum", entry })}
              fitKey={`dual-rsum-${Math.round(width / 40)}`}
              className="min-h-[360px]"
            />
            <ChainGraph
              memory={memory}
              activeFrame={activeFrame}
              used={used}
              rootLabel="ChainRsum"
              selectedNodeId={selectedChainId}
              onSelectNode={(sel) => onSelectNode(sel)}
              fitKey={`dual-chain-${Math.round(width / 40)}`}
              onPresentation={onOpenCinema}
              className="min-h-[360px]"
            />
          </div>
        ) : (
          <ChainGraph
            memory={memory}
            activeFrame={activeFrame}
            used={used}
            rootLabel="ChainRsum"
            selectedNodeId={selectedChainId}
            onSelectNode={(sel) => onSelectNode(sel)}
            fitKey={`insp-chain-${Math.round(width / 40)}`}
            onPresentation={onOpenCinema}
            className="min-h-[380px] flex-1"
          />
        )}

        {/* Contextual Node Detail Drawer (never covers graph) */}
        {selectedNode && (tab === "tree" || tab === "rsum") && (
          <NodeInspectorPanel
            selected={selectedNode}
            memory={memory}
            activeFrame={activeFrame}
            used={used}
            onSelectChainNode={(node) => onSelectNode({ engine: "chainrsum", node })}
            onClose={() => onSelectNode(null)}
          />
        )}
      </div>
    </aside>
  );
}

function Step({
  tone,
  icon,
  label,
  children,
}: {
  tone: "ours" | "rsum" | "ok" | "warn" | "danger" | "neutral";
  icon: React.ReactNode;
  label: string;
  children?: React.ReactNode;
}) {
  const ring = {
    ours: "border-ours-line/40 bg-ours",
    rsum: "border-rsum-line/40 bg-rsum",
    ok: "border-ok/35 bg-ok-soft",
    warn: "border-warn/35 bg-warn-soft",
    danger: "border-danger/35 bg-danger-soft",
    neutral: "border-line bg-elevated",
  }[tone];
  const fg = {
    ours: "text-ours-line",
    rsum: "text-rsum-line",
    ok: "text-ok",
    warn: "text-warn",
    danger: "text-danger",
    neutral: "text-muted",
  }[tone];
  return (
    <li className="relative pl-7.5">
      <span
        className={cx(
          "absolute left-0 top-0.5 flex size-5.5 items-center justify-center rounded-full border shadow-[var(--shadow-xs)]",
          ring,
          fg,
        )}
      >
        {icon}
      </span>
      <div className="text-[13px] font-medium text-fg">{label}</div>
      {children && <div className="mt-1 text-[12px] leading-relaxed text-muted">{children}</div>}
    </li>
  );
}

function TraceView({
  trace,
  title,
  onOpenTree,
}: {
  trace: TraceEvent[];
  title: string;
  onOpenTree: () => void;
}) {
  const steps = trace.filter((e) => e.type !== "response");
  if (!steps.length) {
    return (
      <div className="rounded-2xl border border-dashed border-line bg-elevated/60 px-4 py-10 text-center text-[13px] text-muted">
        Send a message, or click a ChainRsum reply card, to inspect its retrieval trace.
      </div>
    );
  }
  return (
    <div>
      <div className="mb-4 flex items-center justify-between gap-2">
        <p className="min-w-0 truncate text-[12px] text-muted">{title}</p>
        <button
          type="button"
          onClick={onOpenTree}
          className="inline-flex shrink-0 items-center gap-1.5 rounded-lg border border-line bg-elevated px-2.5 py-1 text-[11.5px] font-medium text-accent shadow-[var(--shadow-xs)] hover:border-line-strong cursor-pointer"
        >
          <GitFork className="size-3" /> Compare trees
        </button>
      </div>
      <ol className="ml-2.5 space-y-3.5 border-l border-line pl-0 [&>li]:-ml-[11px]">
        {steps.map((e, i) => {
          const d = e as unknown as TraceDetail;
          switch (e.type) {
            case "categories_selected":
              return (
                <Step key={i} tone="ours" icon={<ArrowRight className="size-3" />} label="Select categories (P_sel)">
                  {d.categories?.length ? (
                    <span className="flex flex-wrap gap-1">
                      {d.categories.map((c) => (
                        <Badge key={c} tone="accent">
                          {c}
                        </Badge>
                      ))}
                    </span>
                  ) : (
                    d.note ?? "None needed — reply without memory"
                  )}
                  {d.parse_ok === false && <span className="ml-1 text-warn">(fallback: all categories)</span>}
                  {d.mode && <span className="ml-1 font-mono text-[11px]">mode: {d.mode}</span>}
                  {d.judge_source === "local" && <Badge tone="ok" className="ml-1">local judge</Badge>}
                </Step>
              );
            case "local_judge_unavailable":
              return (
                <Step key={i} tone="warn" icon={<ArrowRight className="size-3" />} label="Local judge artifact not found">
                  Using remote LLM judge fallback
                </Step>
              );
            case "sel_rescue":
              return (
                <Step key={i} tone="warn" icon={<ArrowRight className="size-3" />} label="Cosine safety net (P_sel returned [])">
                  <span className="flex flex-wrap gap-1">
                    {(d.categories ?? []).map((c) => (
                      <Badge key={c} tone="warn">
                        {c}
                      </Badge>
                    ))}
                  </span>
                </Step>
              );
            case "anchor":
              return (
                <Step
                  key={i}
                  tone="ours"
                  icon={<span className="font-mono text-[9px] font-semibold">A</span>}
                  label={`Starting context in ${d.category}`}
                >
                  {d.start?.length ? (
                    <span className="flex flex-wrap gap-1">
                      {d.start.map((s) => (
                        <Badge key={s.node_id} tone={s.reason === "newest" ? "ok" : "accent"}>
                          v{s.node_id.split("#")[1]} ·{" "}
                          {s.reason === "newest" ? "newest" : `similar ${s.score != null ? s.score.toFixed(2) : ""}`}
                        </Badge>
                      ))}
                    </span>
                  ) : (
                    <span className="font-mono">
                      v{String(d.node_id).split("#")[1]} · cosine {Number(d.score).toFixed(3)}
                    </span>
                  )}
                  <span className="mt-1 block">top-k by similarity + newest version (no LLM call)</span>
                </Step>
              );
            case "sufficiency":
              return (
                <Step
                  key={i}
                  tone={d.sufficient ? "ok" : "danger"}
                  icon={d.sufficient ? <Check className="size-3" /> : <X className="size-3" />}
                  label={`Enough memory? ${d.sufficient ? "Yes" : "No"} (P_suf, step ${d.step})`}
                >
                  {d.judge_source === "local" && <Badge tone="ok" className="mr-1.5">local</Badge>}
                  {!d.sufficient && d.missing ? `Missing: ${d.missing}` : null}
                </Step>
              );
            case "shared_jump":
              return (
                <Step key={i} tone="warn" icon={<Link2 className="size-3" />} label="Chains exhausted: follow shared links">
                  {(d.targets ?? []).join(", ")}
                </Step>
              );
            case "expand":
              return (
                <Step
                  key={i}
                  tone={d.added ? "ok" : "neutral"}
                  icon={<CornerDownRight className="size-3" />}
                  label={`${d.added ? "Added" : "Skipped"} ${String(d.node_id).replace("#", " v")} (P_nbr)`}
                >
                  {d.judge_source === "local" && <Badge tone="ok" className="mr-1.5">local</Badge>}
                  {d.reason}
                </Step>
              );
            case "dedupe":
              return d.removed_sentences ? (
                <Step
                  key={i}
                  tone="neutral"
                  icon={<Scissors className="size-3" />}
                  label={`Removed ${d.removed_sentences} repeated sentence${(d.removed_sentences ?? 0) > 1 ? "s" : ""}`}
                />
              ) : null;
            case "stop_reason":
              return (
                <Step
                  key={i}
                  tone="neutral"
                  icon={<span className="size-1.5 rounded-full bg-current" />}
                  label={`Stop: ${String(d.reason).replace(/_/g, " ")}`}
                />
              );
            case "memory_injected":
              return (
                <Step
                  key={i}
                  tone={d.engine === "rsum" ? "rsum" : "ours"}
                  icon={<ArrowRight className="size-3" />}
                  label={`Injected ${d.tokens} memory tokens`}
                >
                  {d.nodes?.length ? (
                    <span className="font-mono text-[11px]">
                      {d.nodes.map((n) => n.replace("#", " v")).join(", ")}
                    </span>
                  ) : null}
                </Step>
              );
            default:
              return null;
          }
        })}
      </ol>
    </div>
  );
}
