import {
  ChevronLeft, ChevronRight, Gauge, History, Pause, Play, RotateCcw,
} from "lucide-react";
import type { QueryRecord, ReplayFrame } from "../lib/graphUtils";
import { cx } from "../lib/util";

const SPEEDS = [0.5, 1, 1.5, 2] as const;

const PIPELINE_STAGES: { id: ReplayFrame["stage"]; label: string }[] = [
  { id: "submitted", label: "Query" },
  { id: "select", label: "Categories" },
  { id: "retrieve", label: "Retrieve" },
  { id: "reflect", label: "Reflect" },
  { id: "assemble", label: "Assemble" },
  { id: "complete", label: "Response" },
];

/**
 * Shared Retrieval Replay & Query History Control Bar.
 * Controls authentic step-by-step playback synchronized across ChainGraph, RsumGraph, and Trace Log.
 */
export function ReplayBar({
  queryHistory,
  activeUserMsgId,
  onSelectQuery,
  frames,
  frameIdx,
  onFrameIdx,
  playing,
  onTogglePlay,
  onRestart,
  speed,
  onSpeedChange,
  liveStreaming = false,
  compact = false,
}: {
  queryHistory: QueryRecord[];
  activeUserMsgId: number | null;
  onSelectQuery: (userMsgId: number) => void;
  frames: ReplayFrame[];
  frameIdx: number;
  onFrameIdx: (idx: number) => void;
  playing: boolean;
  onTogglePlay: () => void;
  onRestart: () => void;
  speed: number;
  onSpeedChange: (speed: number) => void;
  liveStreaming?: boolean;
  compact?: boolean;
}) {
  const activeFrame = frames.length ? frames[Math.min(frameIdx, frames.length - 1)] : null;
  const currentStageIdx = activeFrame
    ? PIPELINE_STAGES.findIndex((s) => s.id === activeFrame.stage)
    : -1;

  function cycleSpeed() {
    const idx = SPEEDS.indexOf(speed as (typeof SPEEDS)[number]);
    onSpeedChange(SPEEDS[(idx + 1) % SPEEDS.length]);
  }

  return (
    <div className="rounded-2xl border border-line bg-elevated p-3 shadow-[var(--shadow-sm)]">
      {/* Query History Switcher + Playback Buttons */}
      <div className="flex flex-wrap items-center gap-2">
        {queryHistory.length > 0 && (
          <div className="flex min-w-0 flex-1 items-center gap-1.5 rounded-xl border border-line bg-bg px-2.5 py-1">
            <History className="size-3.5 shrink-0 text-muted" />
            <select
              aria-label="Query history"
              value={activeUserMsgId ?? ""}
              onChange={(e) => {
                const v = Number(e.target.value);
                if (v) onSelectQuery(v);
              }}
              className="h-6 min-w-0 flex-1 bg-transparent text-[12px] font-medium text-fg focus:outline-none cursor-pointer"
            >
              {queryHistory.map((q, idx) => {
                const ct = q.chainMsg?.retrieval?.tokens;
                const rt = q.rsumMsg?.retrieval?.tokens;
                const suffix =
                  rt != null && ct != null ? ` (${ct} vs ${rt} tok)` : ct != null ? ` (${ct} tok)` : "";
                return (
                  <option key={q.userMsg.id} value={q.userMsg.id}>
                    Q{idx + 1}: {q.userMsg.content.slice(0, compact ? 34 : 62)}
                    {q.userMsg.content.length > (compact ? 34 : 62) ? "…" : ""}
                    {suffix}
                  </option>
                );
              })}
            </select>
          </div>
        )}

        {frames.length > 0 && (
          <div className="flex flex-wrap items-center gap-1">
            <button
              type="button"
              onClick={onTogglePlay}
              disabled={liveStreaming}
              className="inline-flex h-8 items-center gap-1.5 rounded-xl bg-accent px-3 text-[12px] font-semibold text-accent-fg shadow-[var(--shadow-xs)] transition-all hover:bg-accent-hover active:scale-[0.98] disabled:opacity-50 cursor-pointer"
            >
              {playing ? <Pause className="size-3.5" /> : <Play className="size-3.5" />}
              <span>{playing ? "Pause" : frameIdx >= frames.length - 1 ? "Replay" : "Play"}</span>
            </button>

            <button
              type="button"
              onClick={onRestart}
              disabled={liveStreaming}
              title="Restart from step 1"
              className="inline-flex size-8 items-center justify-center rounded-xl border border-line bg-bg text-muted transition-colors hover:bg-panel-2 hover:text-fg disabled:opacity-40 cursor-pointer"
            >
              <RotateCcw className="size-3.5" />
            </button>

            <button
              type="button"
              onClick={() => onFrameIdx(Math.max(0, frameIdx - 1))}
              disabled={frameIdx <= 0 || liveStreaming}
              title="Previous step"
              className="inline-flex size-8 items-center justify-center rounded-xl border border-line bg-bg text-muted transition-colors hover:bg-panel-2 hover:text-fg disabled:opacity-40 cursor-pointer"
            >
              <ChevronLeft className="size-3.5" />
            </button>

            <button
              type="button"
              onClick={() => onFrameIdx(Math.min(frames.length - 1, frameIdx + 1))}
              disabled={frameIdx >= frames.length - 1 || liveStreaming}
              title="Next step"
              className="inline-flex size-8 items-center justify-center rounded-xl border border-line bg-bg text-muted transition-colors hover:bg-panel-2 hover:text-fg disabled:opacity-40 cursor-pointer"
            >
              <ChevronRight className="size-3.5" />
            </button>

            <button
              type="button"
              onClick={cycleSpeed}
              title="Playback speed"
              className="inline-flex h-8 items-center gap-1 rounded-xl border border-line bg-bg px-2 font-mono text-[11px] font-medium text-muted transition-colors hover:bg-panel-2 hover:text-fg cursor-pointer"
            >
              <Gauge className="size-3" />
              {speed}x
            </button>

            <span className="ml-1 font-mono text-[11px] tabular-nums text-muted">
              {frameIdx + 1}/{frames.length}
            </span>
          </div>
        )}
      </div>

      {/* Timeline Scrubber + 6-Stage Pipeline Indicator */}
      {frames.length > 0 && (
        <div className="mt-2.5 space-y-2">
          <div className="flex items-center gap-1.5">
            <input
              type="range"
              aria-label="Replay timeline scrubber"
              min={0}
              max={Math.max(0, frames.length - 1)}
              value={frameIdx}
              disabled={liveStreaming}
              onChange={(e) => onFrameIdx(Number(e.target.value))}
              className="h-1.5 flex-1 accent-[var(--accent)] cursor-pointer"
            />
          </div>

          {!compact && (
            <div className="flex flex-wrap items-center gap-1.5">
              {PIPELINE_STAGES.map((st, idx) => {
                const done = currentStageIdx > idx;
                const active = currentStageIdx === idx;
                return (
                  <div
                    key={st.id}
                    className={cx(
                      "inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-[10.5px] font-medium transition-colors",
                      active
                        ? "bg-accent-soft text-accent ring-1 ring-accent/30"
                        : done
                          ? "bg-ok-soft text-ok"
                          : "bg-panel text-muted-soft",
                    )}
                  >
                    <span className="font-mono text-[9.5px]">{idx + 1}.</span>
                    <span>{st.label}</span>
                  </div>
                );
              })}
            </div>
          )}

          {activeFrame && (
            <div className="flex items-start gap-2.5 rounded-xl border border-line/80 bg-panel/75 px-3 py-2 text-[12px]">
              <span
                className={cx(
                  "mt-1 size-2 shrink-0 rounded-full",
                  liveStreaming && "animate-pulse",
                  activeFrame.tone === "ok" && "bg-ok",
                  activeFrame.tone === "warn" && "bg-warn",
                  activeFrame.tone === "danger" && "bg-danger",
                  activeFrame.tone === "ours" && "bg-accent",
                  activeFrame.tone === "neutral" && "bg-muted",
                )}
              />
              <div className="min-w-0 flex-1">
                <div className="font-semibold text-fg">{activeFrame.label}</div>
                <div className="mt-0.5 text-[11.5px] leading-snug text-muted">{activeFrame.detail}</div>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

