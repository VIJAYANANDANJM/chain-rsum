import {
  ChevronsDownUp, ChevronsUpDown, Crosshair, LocateFixed, Maximize2, Minimize2,
  RotateCcw, Search, Tag, X, ZoomIn, ZoomOut,
} from "lucide-react";
import { useCallback, useEffect, useRef, useState, type ReactNode } from "react";
import { cx } from "../lib/util";

export interface FocusRequest {
  x: number;
  y: number;
  zoom?: number;
  seq: number;
}

/**
 * Interactive 2.5D pan-and-zoom graph viewport with ResizeObserver auto Fit-to-Screen,
 * mouse-wheel cursor zoom, pointer drag (mouse & touch), and floating research toolbar.
 */
export function GraphStage({
  contentWidth,
  contentHeight,
  fitKey,
  focusTarget,
  searchQuery,
  onSearchChange,
  searchCount,
  onSearchNext,
  canCollapse,
  onExpandAll,
  onCollapseAll,
  showLabels,
  onToggleLabels,
  onPresentation,
  presentationActive,
  topLeftSlot,
  empty,
  className,
  children,
}: {
  contentWidth: number;
  contentHeight: number;
  fitKey?: string | number;
  focusTarget?: FocusRequest | null;
  searchQuery?: string;
  onSearchChange?: (q: string) => void;
  searchCount?: number;
  onSearchNext?: () => void;
  canCollapse?: boolean;
  onExpandAll?: () => void;
  onCollapseAll?: () => void;
  showLabels?: boolean;
  onToggleLabels?: () => void;
  onPresentation?: () => void;
  presentationActive?: boolean;
  topLeftSlot?: ReactNode;
  empty?: boolean;
  className?: string;
  children: ReactNode;
}) {
  const containerRef = useRef<HTMLDivElement>(null);
  const [size, setSize] = useState({ w: 600, h: 420 });
  const [tf, setTf] = useState({ x: 0, y: 0, zoom: 1 });
  const [dragging, setDragging] = useState(false);
  const [searchOpen, setSearchOpen] = useState(false);
  const dragRef = useRef<{ startX: number; startY: number; origX: number; origY: number; moved: boolean } | null>(null);
  const didInitialFitRef = useRef<string | null>(null);

  // Measure available stage space
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const { width, height } = entry.contentRect;
        if (width > 20 && height > 20) {
          setSize({ w: width, h: height });
        }
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const fitToScreen = useCallback(
    (animateWait = false) => {
      if (!contentWidth || !contentHeight || size.w < 40 || size.h < 40) return;
      const padX = 40;
      const padY = 56;
      const rawZoom = Math.min((size.w - padX) / contentWidth, (size.h - padY) / contentHeight);
      const zoom = Math.max(0.36, Math.min(1.12, rawZoom));
      const x = (size.w - contentWidth * zoom) / 2;
      const y = Math.max(24, (size.h - contentHeight * zoom) / 2);
      if (animateWait) {
        requestAnimationFrame(() => setTf({ x, y, zoom }));
      } else {
        setTf({ x, y, zoom });
      }
    },
    [contentWidth, contentHeight, size.w, size.h],
  );

  // Auto Fit-to-Screen when stage mounts, layout changes (`fitKey`), or graph bounds change meaningfully
  useEffect(() => {
    if (empty || size.w < 40 || size.h < 40) return;
    const sig = `${fitKey ?? ""}|${Math.round(contentWidth / 20)}|${Math.round(contentHeight / 20)}`;
    if (didInitialFitRef.current !== sig) {
      didInitialFitRef.current = sig;
      fitToScreen();
    }
  }, [fitKey, contentWidth, contentHeight, size.w, size.h, empty, fitToScreen]);

  // Smoothly pan/zoom onto a requested focus target (node click / search jump)
  const lastSeqRef = useRef<number>(0);
  useEffect(() => {
    if (!focusTarget || focusTarget.seq === lastSeqRef.current) return;
    lastSeqRef.current = focusTarget.seq;
    setTf((cur) => {
      const targetZoom = focusTarget.zoom ?? Math.max(cur.zoom, 0.92);
      return {
        x: size.w / 2 - focusTarget.x * targetZoom,
        y: size.h / 2 - focusTarget.y * targetZoom,
        zoom: targetZoom,
      };
    });
  }, [focusTarget, size.w, size.h]);

  const zoomAt = useCallback(
    (nextZoom: number, clientX?: number, clientY?: number) => {
      const clamped = Math.max(0.3, Math.min(2.0, nextZoom));
      const rect = containerRef.current?.getBoundingClientRect();
      const px = clientX != null && rect ? clientX - rect.left : size.w / 2;
      const py = clientY != null && rect ? clientY - rect.top : size.h / 2;
      setTf((cur) => {
        const ratio = clamped / cur.zoom;
        return {
          zoom: clamped,
          x: px - (px - cur.x) * ratio,
          y: py - (py - cur.y) * ratio,
        };
      });
    },
    [size.w, size.h],
  );

  function handleWheel(e: React.WheelEvent) {
    if (empty) return;
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.1 : 0.91;
    zoomAt(tf.zoom * factor, e.clientX, e.clientY);
  }

  function handlePointerDown(e: React.PointerEvent) {
    if (empty || e.button !== 0) return;
    // Let clicks on interactive buttons/nodes handle themselves unless dragged
    if ((e.target as HTMLElement).closest("[data-toolbar]")) return;
    dragRef.current = {
      startX: e.clientX,
      startY: e.clientY,
      origX: tf.x,
      origY: tf.y,
      moved: false,
    };
  }

  function handlePointerMove(e: React.PointerEvent) {
    const d = dragRef.current;
    if (!d) return;
    const dx = e.clientX - d.startX;
    const dy = e.clientY - d.startY;
    if (!d.moved && Math.hypot(dx, dy) > 4) {
      d.moved = true;
      setDragging(true);
      (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
    }
    if (d.moved) {
      setTf((cur) => ({ ...cur, x: d.origX + dx, y: d.origY + dy }));
    }
  }

  function handlePointerUp(e: React.PointerEvent) {
    if (dragRef.current?.moved) {
      try {
        (e.currentTarget as HTMLElement).releasePointerCapture(e.pointerId);
      } catch {
        /* ignore */
      }
    }
    dragRef.current = null;
    setDragging(false);
  }

  function centerGraph() {
    setTf((cur) => ({
      ...cur,
      x: (size.w - contentWidth * cur.zoom) / 2,
      y: Math.max(24, (size.h - contentHeight * cur.zoom) / 2),
    }));
  }

  const btnCls =
    "inline-flex h-7 items-center justify-center gap-1 rounded-lg px-2 text-[11px] font-medium text-[#929BAA] transition-colors hover:bg-[#263243] hover:text-[#F4F4F5] disabled:opacity-40 cursor-pointer";

  return (
    <div
      ref={containerRef}
      onWheel={handleWheel}
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={handlePointerUp}
      onPointerCancel={handlePointerUp}
      className={cx(
        "graph-stage-canvas relative overflow-hidden rounded-2xl border border-[#263243] select-none touch-none",
        dragging ? "cursor-grabbing" : "cursor-grab",
        className,
      )}
    >
      {/* Top-left slot (e.g. engine badge / legend) */}
      {topLeftSlot && (
        <div data-toolbar className="pointer-events-auto absolute left-3 top-3 z-20 flex items-center gap-2">
          {topLeftSlot}
        </div>
      )}

      {/* Floating Graph Toolbar */}
      {!empty && (
        <div
          data-toolbar
          className="pointer-events-auto absolute right-3 top-3 z-20 flex flex-wrap items-center gap-0.5 rounded-xl border border-[#2C374B] bg-[#191F2A]/92 p-1 shadow-[var(--shadow-md)] backdrop-blur-md"
        >
          {onSearchChange && (
            searchOpen ? (
              <div className="flex items-center gap-1 rounded-lg border border-[#344259] bg-[#101319] px-2">
                <Search className="size-3 text-[#929BAA]" />
                <input
                  autoFocus
                  value={searchQuery ?? ""}
                  onChange={(e) => onSearchChange(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") onSearchNext?.();
                    if (e.key === "Escape") {
                      onSearchChange("");
                      setSearchOpen(false);
                    }
                  }}
                  placeholder="Find node…"
                  className="h-6.5 w-28 bg-transparent text-[11.5px] text-[#F4F4F5] placeholder:text-[#646D7D] focus:outline-none"
                />
                {searchQuery && searchCount !== undefined && (
                  <button
                    type="button"
                    onClick={onSearchNext}
                    className="font-mono text-[10px] text-[#38BDF8] hover:underline cursor-pointer"
                    title="Jump to next match"
                  >
                    {searchCount}
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => {
                    onSearchChange("");
                    setSearchOpen(false);
                  }}
                  aria-label="Close search"
                  className="text-[#929BAA] hover:text-[#F4F4F5] cursor-pointer"
                >
                  <X className="size-3" />
                </button>
              </div>
            ) : (
              <button type="button" onClick={() => setSearchOpen(true)} title="Search nodes" className={btnCls}>
                <Search className="size-3.5" />
              </button>
            )
          )}

          {canCollapse && onExpandAll && onCollapseAll && (
            <>
              <button type="button" onClick={onExpandAll} title="Expand all branches" className={btnCls}>
                <ChevronsUpDown className="size-3.5" />
              </button>
              <button type="button" onClick={onCollapseAll} title="Collapse all branches" className={btnCls}>
                <ChevronsDownUp className="size-3.5" />
              </button>
            </>
          )}

          {onToggleLabels && (
            <button
              type="button"
              onClick={onToggleLabels}
              title={showLabels ? "Hide detailed node snippets" : "Show detailed node snippets"}
              className={cx(btnCls, showLabels && "bg-[#263243] text-[#F4F4F5]")}
            >
              <Tag className="size-3.5" />
            </button>
          )}

          <div className="mx-0.5 h-4 w-px bg-[#2C374B]" />

          <button type="button" onClick={() => zoomAt(tf.zoom - 0.16)} title="Zoom out" className={btnCls}>
            <ZoomOut className="size-3.5" />
          </button>
          <button
            type="button"
            onClick={() => zoomAt(1)}
            title="Reset zoom (100%)"
            className="h-7 rounded-lg px-1.5 font-mono text-[10.5px] tabular-nums text-[#929BAA] hover:bg-[#263243] hover:text-[#F4F4F5] cursor-pointer"
          >
            {Math.round(tf.zoom * 100)}%
          </button>
          <button type="button" onClick={() => zoomAt(tf.zoom + 0.16)} title="Zoom in" className={btnCls}>
            <ZoomIn className="size-3.5" />
          </button>

          <button type="button" onClick={() => fitToScreen()} title="Fit to screen" className={btnCls}>
            <LocateFixed className="size-3.5" />
            <span className="hidden sm:inline">Fit</span>
          </button>
          <button type="button" onClick={centerGraph} title="Center graph" className={btnCls}>
            <Crosshair className="size-3.5" />
          </button>
          <button
            type="button"
            onClick={() => setTf({ x: (size.w - contentWidth) / 2, y: 24, zoom: 1 })}
            title="Reset view"
            className={btnCls}
          >
            <RotateCcw className="size-3" />
          </button>

          {onPresentation && (
            <>
              <div className="mx-0.5 h-4 w-px bg-[#2C374B]" />
              <button
                type="button"
                onClick={onPresentation}
                title={presentationActive ? "Exit presentation mode (Esc)" : "Presentation mode"}
                className={cx(btnCls, presentationActive && "bg-[#38BDF8]/15 text-[#38BDF8]")}
              >
                {presentationActive ? <Minimize2 className="size-3.5" /> : <Maximize2 className="size-3.5" />}
              </button>
            </>
          )}
        </div>
      )}

      {/* Transformed Canvas Layer */}
      {empty ? (
        <div className="flex h-full items-center justify-center p-6">{children}</div>
      ) : (
        <div
          style={{
            width: contentWidth,
            height: contentHeight,
            transform: `translate(${tf.x}px, ${tf.y}px) scale(${tf.zoom})`,
            transformOrigin: "0 0",
            transition: dragging ? "none" : "transform 180ms cubic-bezier(0.16, 1, 0.3, 1)",
          }}
          className="relative will-change-transform"
        >
          {children}
        </div>
      )}
    </div>
  );
}

