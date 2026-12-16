import { AlertTriangle, Ban, Layers } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import type { ReplayFrame } from "../lib/graphUtils";
import { cx } from "../lib/util";
import { GraphStage, type FocusRequest } from "./GraphStage";

export interface RsumNodeData {
  version: number;
  session_id: string;
  memory: string;
  current: boolean;
  tokens: number;
}

function shortText(s: string, max = 66): string {
  const clean = s.replace(/[#*_`>-]/g, " ").replace(/\s+/g, " ").trim();
  return clean.length > max ? clean.slice(0, max - 1) + "…" : clean;
}

function approxTokens(s: string): number {
  return Math.max(1, Math.round(s.trim().length / 4));
}

/**
 * 2.5D Spatial Graph for Rsum:
 * Shows Rsum's actual flat global buffer architecture: Root -> 1 Unstructured Buffer -> M1 (overwritten) -> Mn (active 100%).
 */
export function RsumGraph({
  rsum,
  injectedTokens,
  activeFrame,
  selectedVersion,
  onSelectNode,
  fitKey,
  onPresentation,
  presentationActive,
  externalSearch,
  className,
}: {
  rsum: { memory: string; history: { session_id: string; memory: string }[] } | null;
  injectedTokens?: number | null;
  activeFrame: ReplayFrame | null;
  selectedVersion?: number | null;
  onSelectNode?: (entry: RsumNodeData) => void;
  fitKey?: string | number;
  onPresentation?: () => void;
  presentationActive?: boolean;
  externalSearch?: string;
  className?: string;
}) {
  const [showLabels, setShowLabels] = useState(true);
  const [localSearch, setLocalSearch] = useState("");
  const [hoverEntry, setHoverEntry] = useState<{ entry: RsumNodeData; y: number } | null>(null);
  const [focusTarget, setFocusTarget] = useState<FocusRequest | null>(null);
  const searchIdxRef = useRef(0);

  const search = externalSearch !== undefined ? externalSearch : localSearch;
  const q = search.trim().toLowerCase();

  const entries: RsumNodeData[] = useMemo(() => {
    if (!rsum) return [];
    const list = rsum.history?.length
      ? rsum.history.map((h, i) => ({
          version: i + 1,
          session_id: String(h.session_id),
          memory: h.memory,
          current: i === rsum.history.length - 1,
          tokens: i === rsum.history.length - 1 && injectedTokens != null ? injectedTokens : approxTokens(h.memory),
        }))
      : rsum.memory && rsum.memory !== "none"
        ? [
            {
              version: 1,
              session_id: "1",
              memory: rsum.memory,
              current: true,
              tokens: injectedTokens ?? approxTokens(rsum.memory),
            },
          ]
        : [];
    return list;
  }, [rsum, injectedTokens]);

  // Map ChainRsum's active replay stage onto Rsum's true behavior
  const stage = activeFrame?.stage ?? "complete";
  const phase =
    stage === "submitted"
      ? "idle"
      : stage === "select"
        ? "select"
        : stage === "retrieve" || stage === "reflect"
          ? "search"
          : "inject";

  const contentW = 360;
  const rootW = 204;
  const rootH = 46;
  const rootY = 24;
  const bufW = 224;
  const bufH = 52;
  const bufY = 108;
  const nodeW = 244;
  const nodeH = showLabels ? 88 : 54;
  const nodeStartY = 198;
  const nodeGapY = 30;
  const cxCenter = contentW / 2;
  const contentH = nodeStartY + Math.max(1, entries.length) * nodeH + Math.max(0, entries.length - 1) * nodeGapY + 36;

  const matchedVersions = useMemo(() => {
    if (!q) return [];
    return entries.filter((e) => e.memory.toLowerCase().includes(q) || `m${e.version}`.includes(q)).map((e) => e.version);
  }, [entries, q]);

  const prevSelRef = useRef<number | null | undefined>(null);
  useEffect(() => {
    if (selectedVersion != null && selectedVersion !== prevSelRef.current) {
      prevSelRef.current = selectedVersion;
      const idx = entries.findIndex((e) => e.version === selectedVersion);
      if (idx >= 0) {
        const y = nodeStartY + idx * (nodeH + nodeGapY) + nodeH / 2;
        setFocusTarget({ x: cxCenter, y, seq: Date.now() + Math.random() });
      }
    } else if (selectedVersion == null) {
      prevSelRef.current = null;
    }
  }, [selectedVersion, entries, cxCenter, nodeH]);

  function jumpToSearchMatch() {
    if (!matchedVersions.length) return;
    const ver = matchedVersions[searchIdxRef.current % matchedVersions.length];
    searchIdxRef.current += 1;
    const idx = entries.findIndex((e) => e.version === ver);
    if (idx >= 0) {
      const y = nodeStartY + idx * (nodeH + nodeGapY) + nodeH / 2;
      setFocusTarget({ x: cxCenter, y, zoom: 1, seq: Date.now() });
      onSelectNode?.(entries[idx]);
    }
  }

  const activeTokens = entries.length ? entries[entries.length - 1].tokens : 0;

  return (
    <GraphStage
      contentWidth={contentW}
      contentHeight={contentH}
      fitKey={`${fitKey ?? ""}-${entries.length}`}
      focusTarget={focusTarget}
      searchQuery={externalSearch === undefined ? localSearch : undefined}
      onSearchChange={externalSearch === undefined ? setLocalSearch : undefined}
      searchCount={matchedVersions.length}
      onSearchNext={jumpToSearchMatch}
      showLabels={showLabels}
      onToggleLabels={() => setShowLabels((l) => !l)}
      onPresentation={onPresentation}
      presentationActive={presentationActive}
      empty={!entries.length}
      className={className}
      topLeftSlot={
        <div className="flex items-center gap-2 rounded-xl border border-[#2C374B] bg-[#191F2A]/90 px-2.5 py-1.5 text-[11px] backdrop-blur-md">
          <span className="size-2 rounded-full bg-[#60A5FA] shadow-[0_0_8px_#60A5FA]" />
          <span className="font-semibold text-[#F4F4F5]">Rsum</span>
          <span className="font-mono text-[10px] text-[#929BAA]">
            1 buffer · {activeTokens} tok injected
          </span>
        </div>
      }
    >
      {!entries.length ? (
        <div className="max-w-xs text-center">
          <div className="mx-auto mb-3 flex size-10 items-center justify-center rounded-xl border border-[#2C374B] bg-[#191F2A] text-[#60A5FA]">
            <Layers className="size-5" />
          </div>
          <p className="text-[13.5px] font-medium text-[#F4F4F5]">No Rsum buffer yet</p>
          <p className="mt-1 text-[12px] text-[#929BAA]">
            End a session in Lab to generate Rsum’s single overwritten summary.
          </p>
        </div>
      ) : (
        <div className="relative h-full w-full">
          <svg
            width={contentW}
            height={contentH}
            viewBox={`0 0 ${contentW} ${contentH}`}
            className="pointer-events-none absolute inset-0 block"
          >
            <defs>
              <filter id="glow-blue" x="-25%" y="-25%" width="150%" height="150%">
                <feGaussianBlur stdDeviation="3" result="blur" />
                <feMerge>
                  <feMergeNode in="blur" />
                  <feMergeNode in="SourceGraphic" />
                </feMerge>
              </filter>
              <marker id="rg-arrow-muted" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                <path d="M 0 1.5 L 8 5 L 0 8.5 z" fill="#475569" />
              </marker>
              <marker id="rg-arrow-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                <path d="M 0 1.5 L 8 5 L 0 8.5 z" fill="#60A5FA" />
              </marker>
            </defs>

            {/* Root -> Global Buffer */}
            <line
              x1={cxCenter}
              y1={rootY + rootH}
              x2={cxCenter}
              y2={bufY - 5}
              stroke={phase === "select" ? "#F59E0B" : "#60A5FA"}
              strokeWidth={2}
              strokeDasharray={phase === "select" ? "5 4" : undefined}
              markerEnd="url(#rg-arrow-blue)"
            />

            {/* Global Buffer -> M1 */}
            <line
              x1={cxCenter}
              y1={bufY + bufH}
              x2={cxCenter}
              y2={nodeStartY - 5}
              stroke={entries.length === 1 && phase === "inject" ? "#60A5FA" : "#475569"}
              strokeWidth={1.8}
              strokeDasharray={entries.length > 1 ? "5 4" : undefined}
              markerEnd="url(#rg-arrow-muted)"
            />

            {/* Overwritten Chain M1 -> M2 -> ... -> Mn */}
            {entries.slice(0, -1).map((entry, idx) => {
              const y1 = nodeStartY + idx * (nodeH + nodeGapY) + nodeH;
              const y2 = nodeStartY + (idx + 1) * (nodeH + nodeGapY) - 5;
              const midY = (y1 + y2) / 2;
              return (
                <g key={`rsum-ow-${entry.version}`}>
                  <line
                    x1={cxCenter}
                    y1={y1}
                    x2={cxCenter}
                    y2={y2}
                    stroke={phase === "search" ? "#F87171" : "#64748B"}
                    strokeWidth={1.8}
                    strokeDasharray="5 4"
                    className={phase === "search" ? "animate-edge-flow" : undefined}
                    markerEnd="url(#rg-arrow-muted)"
                  />
                  <rect x={cxCenter + 8} y={midY - 8} width={66} height={16} rx={4} fill="#101319" />
                  <text
                    x={cxCenter + 41}
                    y={midY + 3}
                    textAnchor="middle"
                    fontSize="9.5"
                    fontFamily="JetBrains Mono, monospace"
                    fill={phase === "search" ? "#FCA5A5" : "#929BAA"}
                  >
                    overwrites
                  </text>
                </g>
              );
            })}
          </svg>

          {/* Root Node */}
          <div
            style={{ left: cxCenter - rootW / 2, top: rootY, width: rootW, height: rootH }}
            className="absolute flex items-center justify-center gap-2 rounded-2xl border border-[#60A5FA]/35 bg-gradient-to-b from-[#263243] to-[#191F2A] px-4 shadow-[0_10px_28px_-6px_rgba(0,0,0,0.65),inset_0_1px_0_rgba(255,255,255,0.12)]"
          >
            <Layers className="size-4 text-[#60A5FA]" />
            <span className="truncate text-[13px] font-semibold text-[#F4F4F5]">Rsum Global</span>
          </div>

          {/* Unstructured Global Bucket */}
          <div
            style={{ left: cxCenter - bufW / 2, top: bufY, width: bufW, height: bufH }}
            className={cx(
              "absolute flex items-center justify-between rounded-xl border bg-gradient-to-b from-[#263243] to-[#1E2635] px-3.5 shadow-[0_8px_20px_-6px_rgba(0,0,0,0.55),inset_0_1px_0_rgba(255,255,255,0.08)]",
              phase === "select" ? "border-[#F59E0B]" : "border-[#2E3A4F]",
            )}
          >
            <div>
              <div className="text-[12px] font-semibold text-[#F4F4F5]">Single Flat Summary</div>
              <div className="font-mono text-[10px] text-[#929BAA]">
                {phase === "select" ? "No category filter (P_sel skipped)" : "No topic branches"}
              </div>
            </div>
            {phase === "select" && <AlertTriangle className="size-4 shrink-0 text-[#F59E0B]" />}
          </div>

          {/* Buffer Versions M1..Mn */}
          {entries.map((entry, idx) => {
            const x = cxCenter - nodeW / 2;
            const y = nodeStartY + idx * (nodeH + nodeGapY);
            const isSelected = selectedVersion === entry.version;
            const isInjected = entry.current && phase === "inject";
            const isSearchDead = !entry.current && phase === "search";
            const matchesSearch = !q || entry.memory.toLowerCase().includes(q) || `m${entry.version}`.includes(q);

            return (
              <div
                key={entry.version}
                style={{
                  left: x,
                  top: y,
                  width: nodeW,
                  height: nodeH,
                  opacity: q && !matchesSearch ? 0.28 : entry.current ? 1 : 0.62,
                }}
                onMouseEnter={() => setHoverEntry({ entry, y })}
                onMouseLeave={() => setHoverEntry((h) => (h?.entry.version === entry.version ? null : h))}
                onClick={(e) => {
                  e.stopPropagation();
                  onSelectNode?.(entry);
                }}
                className="group absolute cursor-pointer transition-all duration-200 hover:-translate-y-0.5"
              >
                <div className="pointer-events-none absolute inset-x-1.5 -bottom-1 h-full rounded-xl bg-[#0B0E14]/90" />

                <div
                  className={cx(
                    "relative flex h-full w-full overflow-hidden rounded-xl border bg-gradient-to-b",
                    entry.current
                      ? "from-[#263243] to-[#202938]"
                      : "from-[#1A202C] to-[#151A24] border-dashed",
                    isSelected
                      ? "border-[#F4F4F5] ring-2 ring-[#60A5FA]/60"
                      : isInjected
                        ? "border-[#60A5FA] shadow-[0_0_24px_-4px_rgba(96,165,250,0.48),0_10px_24px_-6px_rgba(0,0,0,0.6),inset_0_1px_0_rgba(255,255,255,0.14)]"
                        : isSearchDead
                          ? "border-[#F87171]/60"
                          : entry.current
                            ? "border-[#60A5FA]/50 shadow-[0_10px_24px_-6px_rgba(0,0,0,0.6),inset_0_1px_0_rgba(255,255,255,0.08)]"
                            : "border-[#2E3A4F]",
                  )}
                >
                  <div
                    className="w-1 shrink-0"
                    style={{ backgroundColor: entry.current ? "#60A5FA" : "#D4943A" }}
                  />
                  <div className="flex min-w-0 flex-1 flex-col justify-between px-2.5 py-2">
                    <div className="flex items-center gap-1.5">
                      <span
                        className={cx(
                          "font-mono text-[11px] font-semibold",
                          entry.current ? "text-[#F4F4F5]" : "line-through text-[#929BAA]",
                        )}
                      >
                        M{entry.version}
                      </span>
                      <span className="font-mono text-[10px] text-[#929BAA]">s{entry.session_id}</span>
                      {entry.current ? (
                        <span className="ml-auto rounded bg-[#60A5FA]/20 px-1.5 py-0.5 font-mono text-[9.5px] font-semibold text-[#93C5FD]">
                          100% · {entry.tokens}t
                        </span>
                      ) : (
                        <span className="ml-auto inline-flex items-center gap-1 rounded bg-[#D4943A]/15 px-1.5 py-0.5 text-[9.5px] font-semibold text-[#E5A54B]">
                          <Ban className="size-2.5 text-[#F87171]" /> Overwritten
                        </span>
                      )}
                    </div>
                    {showLabels && (
                      <p className="line-clamp-2 text-[11.5px] leading-[1.35] text-[#CBD5E1]">
                        {shortText(entry.memory, 78)}
                      </p>
                    )}
                  </div>
                </div>
              </div>
            );
          })}

          {/* Hover preview */}
          {hoverEntry && hoverEntry.entry.version !== selectedVersion && (
            <div
              style={{ left: cxCenter - 120, top: Math.max(8, hoverEntry.y - 84) }}
              className="pointer-events-none absolute z-30 w-60 rounded-xl border border-[#344259] bg-[#191F2A]/96 p-2.5 text-[11.5px] text-[#F4F4F5] shadow-[var(--shadow-lg)] backdrop-blur-md"
            >
              <div className="mb-1 flex items-center justify-between font-mono text-[10px] text-[#929BAA]">
                <span>Rsum · M{hoverEntry.entry.version}</span>
                <span className="text-[#60A5FA]">Click to inspect</span>
              </div>
              <p className="line-clamp-3 leading-snug text-[#E2E8F0]">{shortText(hoverEntry.entry.memory, 180)}</p>
            </div>
          )}
        </div>
      )}
    </GraphStage>
  );
}

