import { ChevronDown, ChevronRight, GitFork, Link2 } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { categoryColor, type ReplayFrame } from "../lib/graphUtils";
import type { MemoryItem, MemoryView, Node } from "../lib/types";
import { cx } from "../lib/util";
import { GraphStage, type FocusRequest } from "./GraphStage";

export type SelectedGraphNode =
  | { engine: "chainrsum"; node: Node }
  | { engine: "chainrsum_cat"; name: string; desc: string; count: number };

function shortText(s: string, max = 64): string {
  const clean = s.replace(/\s+/g, " ").trim();
  return clean.length > max ? clean.slice(0, max - 1) + "…" : clean;
}

/**
 * 2.5D Spatial Knowledge Graph for ChainRsum:
 * Root -> Semantic Category Nodes -> Versioned Summary Chains + Shared Cross-Links.
 */
export function ChainGraph({
  memory,
  activeFrame,
  used = [],
  rootLabel = "ChainRsum Memory",
  selectedNodeId,
  onSelectNode,
  fitKey,
  onPresentation,
  presentationActive,
  externalSearch,
  className,
}: {
  memory: MemoryView | null;
  activeFrame: ReplayFrame | null;
  used?: MemoryItem[];
  rootLabel?: string;
  selectedNodeId?: string | null;
  onSelectNode?: (sel: SelectedGraphNode) => void;
  fitKey?: string | number;
  onPresentation?: () => void;
  presentationActive?: boolean;
  externalSearch?: string;
  className?: string;
}) {
  const [collapsed, setCollapsed] = useState<Set<string>>(new Set());
  const [showLabels, setShowLabels] = useState(true);
  const [localSearch, setLocalSearch] = useState("");
  const [hoverNode, setHoverNode] = useState<{ node: Node; x: number; y: number } | null>(null);
  const [focusTarget, setFocusTarget] = useState<FocusRequest | null>(null);
  const searchIdxRef = useRef(0);

  const search = externalSearch !== undefined ? externalSearch : localSearch;
  const q = search.trim().toLowerCase();

  const cats = useMemo(
    () => (memory ? Object.entries(memory.chains).filter(([, ch]) => ch.length > 0) : []),
    [memory],
  );
  const catMetaMap = useMemo(
    () => new Map((memory?.categories ?? []).map((c) => [c.name, c])),
    [memory],
  );
  const descByCat = useMemo(
    () => new Map((memory?.categories ?? []).map((c) => [c.name, c.description])),
    [memory],
  );
  const byId = useMemo(() => {
    const m = new Map<string, Node>();
    for (const [, ch] of cats) {
      for (const n of ch) m.set(n.node_id, n);
    }
    return m;
  }, [cats]);

  const usedRoles = useMemo(
    () => new Map(used.filter((u) => u.node_id).map((u) => [u.node_id!, u.role ?? ""])),
    [used],
  );

  // Geometry constants designed for crisp readability and zero crowding
  const padX = 36;
  const colW = 216;
  const colGap = 32;
  const rootW = 214;
  const rootH = 48;
  const rootY = 24;
  const catW = 204;
  const catH = 54;
  const catYBase = 114;
  const levelStepY = 82;
  const nodeW = 216;
  const nodeH = showLabels ? 86 : 52;
  const catToNodeGap = 38;
  const nodeGapY = 28;

  const depthOf = (name: string) => name.split(" › ").length;
  const catYFor = (name: string) => catYBase + (depthOf(name) - 1) * levelStepY;
  const nodeStartYFor = (name: string) => catYFor(name) + catH + catToNodeGap;

  const numCols = Math.max(1, cats.length);
  const maxBottom = Math.max(
    catYBase + catH + catToNodeGap + nodeH,
    ...cats.map(([name, ch]) => {
      const count = collapsed.has(name) ? 1 : ch.length;
      const startY = nodeStartYFor(name);
      return collapsed.has(name)
        ? startY + 44
        : startY + count * nodeH + Math.max(0, count - 1) * nodeGapY;
    }),
  );
  const contentW = Math.max(420, padX * 2 + numCols * colW + (numCols - 1) * colGap);
  const contentH = maxBottom + 36;
  const rootX = contentW / 2;

  const layout = useMemo(() => {
    const totalColsW = cats.length * colW + Math.max(0, cats.length - 1) * colGap;
    const startX = (contentW - totalColsW) / 2;
    const catPos = new Map<string, { x: number; cx: number; y: number }>();
    const nodePos = new Map<string, { x: number; y: number; cx: number; cy: number }>();
    cats.forEach(([name, ch], ci) => {
      const cx = startX + ci * (colW + colGap) + colW / 2;
      const cyTop = catYBase + (name.split(" › ").length - 1) * levelStepY;
      const nStart = cyTop + catH + catToNodeGap;
      catPos.set(name, { x: cx - catW / 2, cx, y: cyTop });
      if (!collapsed.has(name)) {
        ch.forEach((n, ni) => {
          const y = nStart + ni * (nodeH + nodeGapY);
          nodePos.set(n.node_id, { x: cx - nodeW / 2, y, cx, cy: y + nodeH / 2 });
        });
      }
    });
    return { catPos, nodePos };
  }, [cats, contentW, collapsed, nodeH]);

  const sharedLinks = useMemo(() => {
    const seen = new Set<string>();
    const links: { a: string; b: string }[] = [];
    for (const [, ch] of cats) {
      for (const n of ch) {
        for (const target of n.shared_with) {
          if (!byId.has(target)) continue;
          const key = n.node_id < target ? `${n.node_id}|${target}` : `${target}|${n.node_id}`;
          if (seen.has(key)) continue;
          seen.add(key);
          links.push({ a: n.node_id, b: target });
        }
      }
    }
    return links;
  }, [cats, byId]);

  const matchedIds = useMemo(() => {
    if (!q) return [];
    const list: string[] = [];
    for (const [, ch] of cats) {
      for (const n of ch) {
        if (n.text.toLowerCase().includes(q) || n.category.toLowerCase().includes(q) || n.node_id.toLowerCase().includes(q)) {
          list.push(n.node_id);
        }
      }
    }
    return list;
  }, [cats, q]);

  // Focus selected node smoothly if clicked from NodeInspector navigation
  const prevSelRef = useRef<string | null | undefined>(null);
  useEffect(() => {
    if (selectedNodeId && selectedNodeId !== prevSelRef.current) {
      prevSelRef.current = selectedNodeId;
      const p = layout.nodePos.get(selectedNodeId);
      if (p) {
        setFocusTarget({ x: p.cx, y: p.cy, seq: Date.now() + Math.random() });
      }
    } else if (!selectedNodeId) {
      prevSelRef.current = null;
    }
  }, [selectedNodeId, layout.nodePos]);

  function jumpToSearchMatch() {
    if (!matchedIds.length) return;
    const id = matchedIds[searchIdxRef.current % matchedIds.length];
    searchIdxRef.current += 1;
    const node = byId.get(id);
    if (node && collapsed.has(node.category)) {
      setCollapsed((s) => {
        const next = new Set(s);
        next.delete(node.category);
        return next;
      });
    }
    const p = layout.nodePos.get(id);
    if (p) setFocusTarget({ x: p.cx, y: p.cy, zoom: 1, seq: Date.now() });
    if (node) onSelectNode?.({ engine: "chainrsum", node });
  }

  function nodeState(n: Node, isLatestInChain: boolean) {
    const matchesSearch =
      !q || n.text.toLowerCase().includes(q) || n.category.toLowerCase().includes(q) || n.node_id.toLowerCase().includes(q);
    if (activeFrame) {
      const isActive = activeFrame.activeNodes.has(n.node_id);
      const isInjected = activeFrame.injected?.has(n.node_id) ?? false;
      const isRetrieved = activeFrame.retrieved.has(n.node_id);
      const isSkipped = activeFrame.skipped.has(n.node_id);
      const isDropped = activeFrame.dropped.has(n.node_id);
      const isAnchor = activeFrame.anchors.has(n.node_id);
      const isNewest = activeFrame.newestNodes.has(n.node_id);
      const via = activeFrame.expandedVia.get(n.node_id);
      const catSelected = activeFrame.selectedCats ? activeFrame.selectedCats.has(n.category) : true;
      const sim = activeFrame.allScores.get(n.node_id);
      return {
        isLatestInChain,
        matchesSearch,
        isActive,
        isInjected,
        isRetrieved,
        isSkipped,
        isDropped,
        isAnchor,
        isNewest,
        via,
        dimmed: (!catSelected && !isRetrieved && !isSkipped) || (q.length > 0 && !matchesSearch),
        sim,
      };
    }
    const role = usedRoles.get(n.node_id) ?? "";
    return {
      isLatestInChain,
      matchesSearch,
      isActive: false,
      isInjected: Boolean(role),
      isRetrieved: Boolean(role),
      isSkipped: false,
      isDropped: false,
      isAnchor: role === "anchor",
      isNewest: role === "newest",
      via: role === "shared" ? ("shared" as const) : role === "neighbour" ? ("neighbour" as const) : undefined,
      dimmed: q.length > 0 && !matchesSearch,
      sim: undefined,
    };
  }

  return (
    <GraphStage
      contentWidth={contentW}
      contentHeight={contentH}
      fitKey={`${fitKey ?? ""}-${cats.length}-${memory?.node_count ?? 0}`}
      focusTarget={focusTarget}
      searchQuery={externalSearch === undefined ? localSearch : undefined}
      onSearchChange={externalSearch === undefined ? setLocalSearch : undefined}
      searchCount={matchedIds.length}
      onSearchNext={jumpToSearchMatch}
      canCollapse={cats.length > 0}
      onExpandAll={() => setCollapsed(new Set())}
      onCollapseAll={() => setCollapsed(new Set(cats.map(([name]) => name)))}
      showLabels={showLabels}
      onToggleLabels={() => setShowLabels((l) => !l)}
      onPresentation={onPresentation}
      presentationActive={presentationActive}
      empty={!cats.length}
      className={className}
      topLeftSlot={
        <div className="flex items-center gap-2 rounded-xl border border-[#2C374B] bg-[#191F2A]/90 px-2.5 py-1.5 text-[11px] backdrop-blur-md">
          <span className="size-2 rounded-full bg-[#38BDF8] shadow-[0_0_8px_#38BDF8]" />
          <span className="font-semibold text-[#F4F4F5]">ChainRsum</span>
          <span className="font-mono text-[10px] text-[#929BAA]">
            {cats.length} topics · {memory?.node_count ?? 0} nodes
          </span>
        </div>
      }
    >
      {!cats.length ? (
        <div className="max-w-xs text-center">
          <div className="mx-auto mb-3 flex size-10 items-center justify-center rounded-xl border border-[#2C374B] bg-[#191F2A] text-[#38BDF8]">
            <GitFork className="size-5" />
          </div>
          <p className="text-[13.5px] font-medium text-[#F4F4F5]">No ChainRsum nodes yet</p>
          <p className="mt-1 text-[12px] text-[#929BAA]">
            End a session, load a demo preset, or import Live chats to build topic chains.
          </p>
        </div>
      ) : (
        <div className="relative h-full w-full">
          {/* SVG Connections Layer */}
          <svg
            width={contentW}
            height={contentH}
            viewBox={`0 0 ${contentW} ${contentH}`}
            className="pointer-events-none absolute inset-0 block"
          >
            <defs>
              <filter id="glow-cyan" x="-25%" y="-25%" width="150%" height="150%">
                <feGaussianBlur stdDeviation="3" result="blur" />
                <feMerge>
                  <feMergeNode in="blur" />
                  <feMergeNode in="SourceGraphic" />
                </feMerge>
              </filter>
              <marker id="cg-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                <path d="M 0 1.5 L 8 5 L 0 8.5 z" fill="#475569" />
              </marker>
              <marker id="cg-arrow-cyan" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                <path d="M 0 1.5 L 8 5 L 0 8.5 z" fill="#38BDF8" />
              </marker>
              <marker id="cg-arrow-green" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                <path d="M 0 1.5 L 8 5 L 0 8.5 z" fill="#34D399" />
              </marker>
              <marker id="cg-arrow-violet" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                <path d="M 0 1.5 L 8 5 L 0 8.5 z" fill="#A78BFA" />
              </marker>
            </defs>

            {/* Root -> Top-Level Categories & Parent -> Subtopic Tree Edges */}
            {cats.map(([name]) => {
              const cp = layout.catPos.get(name);
              if (!cp) return null;
              const meta = catMetaMap.get(name);
              const parentPos = meta?.parent ? layout.catPos.get(meta.parent) : undefined;
              const selected = activeFrame?.selectedCats ? activeFrame.selectedCats.has(name) : false;
              const dimmed = activeFrame?.selectedCats ? !selected : false;
              const catCol = categoryColor(name).hex;
              const x1 = parentPos ? parentPos.cx : rootX;
              const y1 = parentPos ? parentPos.y + catH : rootY + rootH;
              const x2 = cp.cx;
              const y2 = cp.y;
              const midY = (y1 + y2) / 2;
              return (
                <path
                  key={`root-edge-${name}`}
                  d={`M ${x1} ${y1} C ${x1} ${midY}, ${x2} ${midY}, ${x2} ${y2}`}
                  fill="none"
                  stroke={selected ? "#38BDF8" : catCol}
                  strokeWidth={selected ? 2.6 : parentPos ? 2.0 : 1.7}
                  strokeDasharray={parentPos ? "4 3" : undefined}
                  strokeOpacity={dimmed ? 0.16 : selected ? 0.95 : 0.55}
                  filter={selected ? "url(#glow-cyan)" : undefined}
                />
              );
            })}

            {/* Category -> First Node & Chain Version Edges */}
            {cats.map(([name, ch]) => {
              const cp = layout.catPos.get(name);
              if (!cp || !ch.length || collapsed.has(name)) return null;
              const first = layout.nodePos.get(ch[0].node_id);
              const catSelected = activeFrame?.selectedCats ? activeFrame.selectedCats.has(name) : false;
              const catDimmed = activeFrame?.selectedCats ? !catSelected : false;

              return (
                <g key={`chain-edges-${name}`}>
                  {first && (
                    <line
                      x1={cp.cx}
                      y1={cp.y + catH}
                      x2={first.cx}
                      y2={first.y - 5}
                      stroke={catSelected ? "#38BDF8" : "#475569"}
                      strokeWidth={catSelected ? 2.4 : 1.75}
                      strokeOpacity={catDimmed ? 0.2 : 0.9}
                      markerEnd={catSelected ? "url(#cg-arrow-cyan)" : "url(#cg-arrow)"}
                    />
                  )}
                  {ch.slice(0, -1).map((n, idx) => {
                    const next = ch[idx + 1];
                    const p1 = layout.nodePos.get(n.node_id);
                    const p2 = layout.nodePos.get(next.node_id);
                    if (!p1 || !p2) return null;
                    const activeE = activeFrame?.activeEdge;
                    const isExpanding =
                      activeE &&
                      ((activeE.from === n.node_id && activeE.to === next.node_id) ||
                        (activeE.from === next.node_id && activeE.to === n.node_id));
                    const bothRetrieved =
                      activeFrame?.retrieved.has(n.node_id) && activeFrame?.retrieved.has(next.node_id);
                    const stroke = isExpanding
                      ? activeE.kind === "skip"
                        ? "#F87171"
                        : "#34D399"
                      : bothRetrieved
                        ? "#34D399"
                        : catSelected
                          ? "#38BDF8"
                          : "#475569";
                    const marker =
                      isExpanding || bothRetrieved
                        ? "url(#cg-arrow-green)"
                        : catSelected
                          ? "url(#cg-arrow-cyan)"
                          : "url(#cg-arrow)";

                    return (
                      <line
                        key={`${n.node_id}->${next.node_id}`}
                        x1={p1.cx}
                        y1={p1.y + nodeH}
                        x2={p2.cx}
                        y2={p2.y - 5}
                        stroke={stroke}
                        strokeWidth={isExpanding ? 3 : bothRetrieved ? 2.4 : 1.75}
                        strokeDasharray={isExpanding ? "6 4" : undefined}
                        className={isExpanding ? "animate-edge-flow" : undefined}
                        strokeOpacity={catDimmed ? 0.2 : 0.92}
                        filter={isExpanding || bothRetrieved ? "url(#glow-cyan)" : undefined}
                        markerEnd={marker}
                      />
                    );
                  })}
                </g>
              );
            })}

            {/* Cross-category shared_with arches */}
            {sharedLinks.map(({ a, b }) => {
              const p1 = layout.nodePos.get(a);
              const p2 = layout.nodePos.get(b);
              if (!p1 || !p2) return null;
              const isHighlighted =
                activeFrame?.sharedTargets.has(a) ||
                activeFrame?.sharedTargets.has(b) ||
                (activeFrame?.activeEdge?.kind === "shared" &&
                  ((activeFrame.activeEdge.from === a && activeFrame.activeEdge.to === b) ||
                    (activeFrame.activeEdge.from === b && activeFrame.activeEdge.to === a))) ||
                hoverNode?.node.node_id === a ||
                hoverNode?.node.node_id === b ||
                selectedNodeId === a ||
                selectedNodeId === b;

              const left = p1.cx <= p2.cx ? p1 : p2;
              const right = p1.cx <= p2.cx ? p2 : p1;
              const sx = left.x + nodeW;
              const sy = left.cy;
              const tx = right.x;
              const ty = right.cy;
              const arcY = Math.min(sy, ty) - 34;
              const midX = (sx + tx) / 2;

              return (
                <path
                  key={`shared-${a}-${b}`}
                  d={
                    Math.abs(p1.cx - p2.cx) < 1
                      ? `M ${p1.x} ${p1.cy} Q ${p1.x - 36} ${(p1.cy + p2.cy) / 2} ${p2.x} ${p2.cy}`
                      : `M ${sx} ${sy} Q ${midX} ${arcY} ${tx} ${ty}`
                  }
                  fill="none"
                  stroke={isHighlighted ? "#A78BFA" : "#64748B"}
                  strokeWidth={isHighlighted ? 2.6 : 1.4}
                  strokeDasharray="5 4"
                  className={isHighlighted ? "animate-edge-flow" : undefined}
                  strokeOpacity={isHighlighted ? 0.95 : 0.4}
                  markerEnd={isHighlighted ? "url(#cg-arrow-violet)" : undefined}
                />
              );
            })}
          </svg>

          {/* 2.5D Root Card */}
          <div
            style={{ left: rootX - rootW / 2, top: rootY, width: rootW, height: rootH }}
            className="absolute flex items-center justify-center gap-2 rounded-2xl border border-[#38BDF8]/35 bg-gradient-to-b from-[#263243] to-[#191F2A] px-4 shadow-[0_10px_28px_-6px_rgba(0,0,0,0.65),inset_0_1px_0_rgba(255,255,255,0.12)]"
          >
            <GitFork className="size-4 text-[#38BDF8]" />
            <span className="truncate text-[13px] font-semibold text-[#F4F4F5]">{rootLabel}</span>
          </div>

          {/* 2.5D Category Group Cards */}
          {cats.map(([name, ch]) => {
            const cp = layout.catPos.get(name);
            if (!cp) return null;
            const col = categoryColor(name);
            const selected = activeFrame?.selectedCats ? activeFrame.selectedCats.has(name) : false;
            const dimmed = activeFrame?.selectedCats ? !selected : false;
            const isCollapsed = collapsed.has(name);

            return (
              <div
                key={`cat-${name}`}
                style={{
                  left: cp.x,
                  top: cp.y,
                  width: catW,
                  height: catH,
                  opacity: dimmed ? 0.35 : 1,
                }}
                onClick={(e) => {
                  e.stopPropagation();
                  onSelectNode?.({
                    engine: "chainrsum_cat",
                    name,
                    desc: descByCat.get(name) ?? "",
                    count: ch.length,
                  });
                }}
                className={cx(
                  "group absolute flex cursor-pointer items-center gap-2.5 rounded-xl border bg-gradient-to-b from-[#263243] to-[#1E2635] px-3 transition-all duration-200",
                  selected
                    ? "border-[#38BDF8] shadow-[0_0_20px_-4px_rgba(56,189,248,0.45),inset_0_1px_0_rgba(255,255,255,0.14)]"
                    : "border-[#2E3A4F] shadow-[0_8px_20px_-6px_rgba(0,0,0,0.55),inset_0_1px_0_rgba(255,255,255,0.08)] hover:border-[#4B5E7D]",
                )}
              >
                <span
                  className="size-2.5 shrink-0 rounded-full"
                  style={{ backgroundColor: col.hex, boxShadow: `0 0 10px ${col.hex}88` }}
                />
                <div className="min-w-0 flex-1">
                  <div className="flex items-center gap-1.5">
                    <span className="truncate text-[12.5px] font-semibold text-[#F4F4F5]">
                      {name.includes(" › ") ? name.split(" › ").slice(-1)[0] : name}
                    </span>
                    {catMetaMap.get(name)?.status === "split" && (
                      <span className="shrink-0 rounded bg-[#D4943A]/20 px-1 py-0.5 text-[9px] font-semibold text-[#E5A54B]">
                        split
                      </span>
                    )}
                    {catMetaMap.get(name)?.status === "merged" && (
                      <span className="shrink-0 rounded bg-[#64748B]/25 px-1 py-0.5 text-[9px] font-semibold text-[#94A3B8]">
                        merged
                      </span>
                    )}
                  </div>
                  <div className="font-mono text-[10px] text-[#929BAA]">
                    {ch.length} version{ch.length > 1 ? "s" : ""}
                  </div>
                </div>
                <button
                  type="button"
                  onClick={(e) => {
                    e.stopPropagation();
                    setCollapsed((prev) => {
                      const next = new Set(prev);
                      if (next.has(name)) next.delete(name);
                      else next.add(name);
                      return next;
                    });
                  }}
                  title={isCollapsed ? "Expand chain" : "Collapse chain"}
                  className="rounded-md p-1 text-[#929BAA] hover:bg-[#191F2A] hover:text-[#F4F4F5] cursor-pointer"
                >
                  {isCollapsed ? <ChevronRight className="size-3.5" /> : <ChevronDown className="size-3.5" />}
                </button>
              </div>
            );
          })}

          {/* Collapsed deck placeholder badges */}
          {cats.map(([name, ch]) => {
            if (!collapsed.has(name)) return null;
            const cp = layout.catPos.get(name);
            if (!cp) return null;
            return (
              <button
                key={`collapsed-${name}`}
                type="button"
                onClick={() =>
                  setCollapsed((prev) => {
                    const next = new Set(prev);
                    next.delete(name);
                    return next;
                  })
                }
                style={{ left: cp.cx - nodeW / 2, top: nodeStartYFor(name), width: nodeW, height: 44 }}
                className="absolute flex items-center justify-center rounded-xl border border-dashed border-[#344259] bg-[#191F2A]/85 font-mono text-[11px] text-[#929BAA] transition-colors hover:border-[#38BDF8] hover:text-[#F4F4F5] cursor-pointer"
              >
                + {ch.length} hidden node{ch.length > 1 ? "s" : ""}
              </button>
            );
          })}

          {/* 2.5D Layered Memory Version Cards */}
          {cats.map(([name, ch]) => {
            if (collapsed.has(name)) return null;
            const col = categoryColor(name);
            return ch.map((n, idx) => {
              const pos = layout.nodePos.get(n.node_id);
              if (!pos) return null;
              const isLatest = idx === ch.length - 1;
              const v = nodeState(n, isLatest);
              const isSelected = selectedNodeId === n.node_id;

              let borderCls = "border-[#2E3A4F] hover:border-[#4B5E7D]";
              let statusLabel = isLatest ? "Current" : "Historical";
              let statusColor = isLatest ? "bg-[#34D399]/15 text-[#34D399]" : "bg-[#D4943A]/15 text-[#E5A54B]";
              let stripColor = col.hex;
              let glowShadow = "shadow-[0_10px_24px_-6px_rgba(0,0,0,0.6),inset_0_1px_0_rgba(255,255,255,0.08)]";

              if (v.isAnchor) {
                borderCls = "border-[#38BDF8]";
                statusLabel = "Anchor";
                statusColor = "bg-[#38BDF8]/18 text-[#38BDF8]";
                stripColor = "#38BDF8";
                glowShadow = "shadow-[0_0_24px_-4px_rgba(56,189,248,0.45),0_10px_24px_-6px_rgba(0,0,0,0.6),inset_0_1px_0_rgba(255,255,255,0.14)]";
              } else if (v.isNewest || (v.isRetrieved && v.via !== "shared")) {
                borderCls = "border-[#34D399]";
                statusLabel = v.isNewest ? "Newest" : "Expanded";
                statusColor = "bg-[#34D399]/18 text-[#34D399]";
                stripColor = "#34D399";
                glowShadow = "shadow-[0_0_22px_-4px_rgba(52,211,153,0.4),0_10px_24px_-6px_rgba(0,0,0,0.6),inset_0_1px_0_rgba(255,255,255,0.12)]";
              } else if (v.isRetrieved && v.via === "shared") {
                borderCls = "border-[#A78BFA]";
                statusLabel = "Shared";
                statusColor = "bg-[#A78BFA]/20 text-[#C4B5FD]";
                stripColor = "#A78BFA";
                glowShadow = "shadow-[0_0_22px_-4px_rgba(167,139,250,0.42),0_10px_24px_-6px_rgba(0,0,0,0.6)]";
              } else if (v.isSkipped) {
                borderCls = "border-[#F87171]/60 border-dashed";
                statusLabel = "Skipped";
                statusColor = "bg-[#F87171]/15 text-[#FCA5A5]";
                stripColor = "#F87171";
              }

              if (isSelected) {
                borderCls = "border-[#F4F4F5] ring-2 ring-[#38BDF8]/60";
              }

              return (
                <div
                  key={n.node_id}
                  style={{
                    left: pos.x,
                    top: pos.y,
                    width: nodeW,
                    height: nodeH,
                    opacity: v.dimmed ? 0.28 : v.isDropped ? 0.52 : 1,
                  }}
                  onMouseEnter={() => setHoverNode({ node: n, x: pos.x + nodeW / 2, y: pos.y })}
                  onMouseLeave={() => setHoverNode((h) => (h?.node.node_id === n.node_id ? null : h))}
                  onClick={(e) => {
                    e.stopPropagation();
                    onSelectNode?.({ engine: "chainrsum", node: n });
                  }}
                  className={cx(
                    "group absolute cursor-pointer transition-all duration-200 hover:-translate-y-0.5",
                  )}
                >
                  {/* 2.5D bottom depth plate */}
                  <div className="pointer-events-none absolute inset-x-1.5 -bottom-1 h-full rounded-xl bg-[#0B0E14]/90" />

                  {/* Main elevated card surface */}
                  <div
                    className={cx(
                      "relative flex h-full w-full overflow-hidden rounded-xl border bg-gradient-to-b from-[#263243] to-[#202938]",
                      borderCls,
                      glowShadow,
                    )}
                  >
                    <div className="w-1 shrink-0" style={{ backgroundColor: stripColor }} />
                    <div className="flex min-w-0 flex-1 flex-col justify-between px-2.5 py-2">
                      <div className="flex items-center gap-1.5">
                        <span className="font-mono text-[11px] font-semibold text-[#F4F4F5]">v{n.version}</span>
                        <span className="font-mono text-[10px] text-[#929BAA]">s{String(n.session_id)}</span>
                        {v.sim !== undefined && (
                          <span className="font-mono text-[9.5px] text-[#38BDF8]">{v.sim.toFixed(2)}</span>
                        )}
                        <span className={cx("ml-auto rounded px-1.5 py-0.5 text-[9.5px] font-semibold", statusColor)}>
                          {statusLabel}
                        </span>
                        {n.shared_with.length > 0 && <Link2 className="size-2.5 shrink-0 text-[#A78BFA]" />}
                      </div>

                      {showLabels && (
                        <p className="line-clamp-2 text-[11.5px] leading-[1.35] text-[#CBD5E1]">
                          {shortText(n.text, 72)}
                        </p>
                      )}
                    </div>
                  </div>
                </div>
              );
            });
          })}

          {/* Subtle non-blocking hover preview tooltip inside graph coordinates */}
          {hoverNode && hoverNode.node.node_id !== selectedNodeId && (
            <div
              style={{
                left: Math.min(contentW - 248, Math.max(8, hoverNode.x - 120)),
                top: Math.max(8, hoverNode.y - 84),
              }}
              className="pointer-events-none absolute z-30 w-60 rounded-xl border border-[#344259] bg-[#191F2A]/96 p-2.5 text-[11.5px] text-[#F4F4F5] shadow-[var(--shadow-lg)] backdrop-blur-md"
            >
              <div className="mb-1 flex items-center justify-between font-mono text-[10px] text-[#929BAA]">
                <span>
                  {hoverNode.node.category} · v{hoverNode.node.version}
                </span>
                <span className="text-[#38BDF8]">Click to inspect</span>
              </div>
              <p className="line-clamp-3 leading-snug text-[#E2E8F0]">{hoverNode.node.text}</p>
            </div>
          )}
        </div>
      )}
    </GraphStage>
  );
}

