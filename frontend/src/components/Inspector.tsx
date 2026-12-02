import { ArrowRight, Check, CornerDownRight, Link2, Scissors, X } from "lucide-react";
import { useState } from "react";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import type { MemoryItem, MemoryView, TraceDetail, TraceEvent } from "../lib/types";
import { cx } from "../lib/util";
import { Badge } from "./ui";

/** Lab right pane: retrieval trace of the selected reply + the category chains. */
export function Inspector({ memory, trace, used, title }: {
  memory: MemoryView | null;
  trace: TraceEvent[];
  used: MemoryItem[];
  title: string;
}) {
  const [tab, setTab] = useState<"trace" | "chains">("trace");
  return (
    <aside className="flex h-full w-[380px] shrink-0 flex-col border-l border-line bg-panel">
      <div role="tablist" aria-label="Inspector" className="flex items-center gap-1 border-b border-line px-3 pt-3">
        {(["trace", "chains"] as const).map((t) => (
          <button key={t} role="tab" aria-selected={tab === t} onClick={() => setTab(t)}
            className={cx("-mb-px border-b-2 px-2.5 pb-2 text-[13px] font-medium cursor-pointer",
              tab === t ? "border-accent text-fg" : "border-transparent text-muted hover:text-fg")}>
            {t === "trace" ? "Retrieval trace" : "Chains"}
          </button>
        ))}
      </div>
      <div className="flex-1 overflow-y-auto scroll-thin p-3">
        {tab === "trace" ? <TraceView trace={trace} title={title} /> : <ChainsView memory={memory} used={used} />}
      </div>
    </aside>
  );
}

function Step({ tone, icon, label, children }: {
  tone: "ours" | "rsum" | "ok" | "warn" | "danger" | "neutral"; icon: React.ReactNode; label: string;
  children?: React.ReactNode;
}) {
  const ring = { ours: "border-ours-line/50 bg-ours", rsum: "border-rsum-line/50 bg-rsum", ok: "border-line bg-bg",
    warn: "border-line bg-bg", danger: "border-line bg-bg", neutral: "border-line bg-bg" }[tone];
  const fg = { ours: "text-ours-line", rsum: "text-rsum-line", ok: "text-ok", warn: "text-warn", danger: "text-danger",
    neutral: "text-muted" }[tone];
  return (
    <li className="relative pl-7">
      <span className={cx("absolute left-0 top-0.5 flex size-5 items-center justify-center rounded-full border", ring, fg)}>
        {icon}
      </span>
      <div className="text-[13px] font-medium">{label}</div>
      {children && <div className="mt-0.5 text-[12.5px] text-muted">{children}</div>}
    </li>
  );
}

function TraceView({ trace, title }: { trace: TraceEvent[]; title: string }) {
  const steps = trace.filter((e) => e.type !== "response");
  if (!steps.length)
    return <p className="text-[13px] text-muted">Send a message, or click a ChainRsum reply, to see how memory was searched.</p>;
  return (
    <div>
      <p className="mb-3 text-[12px] text-muted">{title}</p>
      <ol className="space-y-3 border-l border-line ml-2.5 pl-0 [&>li]:-ml-2.5">
        {steps.map((e, i) => {
          const d = e as unknown as TraceDetail;
          switch (e.type) {
            case "categories_selected":
              return (
                <Step key={i} tone="ours" icon={<ArrowRight className="size-3" />} label="Select categories (P_sel)">
                  {d.categories?.length ? (
                    <span className="flex flex-wrap gap-1">{d.categories.map((c) =>
                      <Badge key={c} tone="accent">{c}</Badge>)}</span>
                  ) : d.note ?? "None needed — reply without memory"}
                  {d.parse_ok === false && <span className="ml-1 text-warn">(fallback: all categories)</span>}
                  {d.mode && <span> mode: {d.mode}</span>}
                </Step>
              );
            case "anchor":
              return (
                <Step key={i} tone="ours" icon={<span className="text-[9px] font-semibold">A</span>}
                  label={`Starting context in ${d.category}`}>
                  {d.start?.length ? (
                    <span className="flex flex-wrap gap-1">
                      {d.start.map((s) => (
                        <Badge key={s.node_id} tone={s.reason === "newest" ? "ok" : "accent"}>
                          v{s.node_id.split("#")[1]} · {s.reason === "newest" ? "newest"
                            : `similar ${s.score != null ? s.score.toFixed(2) : ""}`}
                        </Badge>
                      ))}
                    </span>
                  ) : <>v{String(d.node_id).split("#")[1]} · cosine {Number(d.score).toFixed(3)}</>}
                  <span className="mt-0.5 block">top-k by similarity + newest version (no LLM call)</span>
                </Step>
              );
            case "sufficiency":
              return (
                <Step key={i} tone={d.sufficient ? "ok" : "danger"}
                  icon={d.sufficient ? <Check className="size-3" /> : <X className="size-3" />}
                  label={`Enough memory? ${d.sufficient ? "Yes" : "No"} (P_suf, step ${d.step})`}>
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
                <Step key={i} tone={d.added ? "warn" : "neutral"} icon={<CornerDownRight className="size-3" />}
                  label={`${d.added ? "Added" : "Skipped"} ${String(d.node_id).replace("#", " v")} (P_nbr)`}>
                  {d.reason}
                </Step>
              );
            case "dedupe":
              return d.removed_sentences ? (
                <Step key={i} tone="neutral" icon={<Scissors className="size-3" />}
                  label={`Removed ${d.removed_sentences} repeated sentence${(d.removed_sentences ?? 0) > 1 ? "s" : ""}`} />
              ) : null;
            case "stop_reason":
              return (
                <Step key={i} tone="neutral" icon={<span className="size-1.5 rounded-full bg-current" />}
                  label={`Stop: ${String(d.reason).replace(/_/g, " ")}`} />
              );
            case "memory_injected":
              return (
                <Step key={i} tone={d.engine === "rsum" ? "rsum" : "ours"} icon={<ArrowRight className="size-3" />}
                  label={`Injected ${d.tokens} memory tokens`}>
                  {d.nodes?.length ? d.nodes.map((n) => n.replace("#", " v")).join(", ") : null}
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

function ChainsView({ memory, used }: { memory: MemoryView | null; used: MemoryItem[] }) {
  if (!memory) return <p className="text-[13px] text-muted">Loading memory…</p>;
  const roles = new Map(used.filter((u) => u.node_id).map((u) => [u.node_id!, u.role ?? ""]));
  const cats = Object.entries(memory.chains).filter(([, ch]) => ch.length);
  return (
    <div className="space-y-4">
      {memory.rsum && (
        <section>
          <h3 className="mb-1.5 text-[12px] font-medium text-muted">Rsum · single global memory (overwritten each session)</h3>
          <div className="prose prose-xs prose-chat max-w-none max-h-56 overflow-y-auto scroll-thin rounded-lg border border-rsum-line/40 bg-rsum px-3 py-2 text-[12px] [&_p]:my-1 [&_li]:my-0 [&_ol]:my-1 [&_ul]:my-1">
            <Markdown remarkPlugins={[remarkGfm]}>{memory.rsum.memory}</Markdown>
          </div>
        </section>
      )}
      <h3 className="text-[12px] font-medium text-muted">ChainRsum · {memory.node_count} versioned nodes</h3>
      {!cats.length && <p className="text-[13px] text-muted">No memory yet. End a session to write one.</p>}
      {cats.map(([cat, chain]) => (
        <section key={cat}>
          <div className="mb-1.5 flex items-center gap-2">
            <span className="text-[13px] font-medium">{cat}</span>
            <span className="text-[11px] text-muted">{chain.length} version{chain.length > 1 ? "s" : ""}</span>
          </div>
          <ol className="space-y-1.5">
            {chain.map((n, i) => {
              const role = roles.get(n.node_id);
              return (
                <li key={n.node_id}>
                  {i > 0 && <div className="ml-4 h-2 border-l border-store-line/60" />}
                  <div className={cx("rounded-lg border px-3 py-2 text-[12.5px]",
                    role ? "border-accent bg-accent-soft/60" : "border-store-line/40 bg-store")}>
                    <div className="mb-0.5 flex items-center gap-2 text-[11px] text-muted">
                      <span className="font-medium text-fg">v{n.version}</span>
                      <span>session {String(n.session_id)}</span>
                      {role === "anchor" && <Badge tone="accent">similar</Badge>}
                      {role === "newest" && <Badge tone="ok">current</Badge>}
                      {role === "neighbour" && <Badge tone="warn">expanded</Badge>}
                      {role === "shared" && <Badge tone="warn">shared</Badge>}
                      {n.shared_with.length > 0 && <span title="shared with">↔ {n.shared_with.join(", ")}</span>}
                    </div>
                    <div>{n.text}</div>
                    {n.delta && n.delta !== "initial version" && (
                      <div className="mt-1 line-clamp-2 text-[11.5px] text-muted" title={n.delta}>Changed: {n.delta}</div>
                    )}
                  </div>
                </li>
              );
            })}
          </ol>
        </section>
      ))}
    </div>
  );
}
