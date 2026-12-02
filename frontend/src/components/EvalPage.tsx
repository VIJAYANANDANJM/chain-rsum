import { ArrowLeft, Calculator, Download, Play, Square } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { api, ApiError } from "../lib/api";
import type { CI, EngineResult, EvalEstimate, EvalOptions, EvalRun, ModelChoice, RunSummary } from "../lib/types";
import { cx, engineLabel } from "../lib/util";
import { Badge, Button, Spinner } from "./ui";

const STATUS_TONE: Record<string, "ok" | "warn" | "danger" | "neutral" | "accent"> = {
  done: "ok", running: "accent", stopped: "neutral", quota: "warn", error: "danger", unknown: "neutral",
};
const mean = (v: number | CI | undefined) => (typeof v === "number" ? v : v?.mean ?? 0);

/** Lab "Evaluation" page: configure, estimate, run and read benchmark runs. */
export function EvalPage({ choice, onBack, toast }: {
  choice: ModelChoice | null; onBack: () => void; toast: (t: string, tone?: "ok" | "danger" | "neutral") => void;
}) {
  const [opts, setOpts] = useState<EvalOptions | null>(null);
  const [runs, setRuns] = useState<EvalRun[]>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const [run, setRun] = useState<EvalRun | null>(null);
  const [dataset, setDataset] = useState("probes");
  const [engines, setEngines] = useState<string[]>(["rsum", "chainrsum"]);
  const [n, setN] = useState(5);
  const [maxItems, setMaxItems] = useState(0);
  const [style, setStyle] = useState<"paper" | "chat">("paper");
  const [est, setEst] = useState<EvalEstimate | null>(null);
  const [busy, setBusy] = useState(false);

  const loadRuns = useCallback(() => api<EvalRun[]>("/eval/runs").then(setRuns).catch(() => {}), []);
  useEffect(() => {
    api<EvalOptions>("/eval/options").then(setOpts).catch(() => toast("Could not load evaluation options.", "danger"));
    loadRuns();
  }, [loadRuns, toast]);
  useEffect(() => { if (!selected && runs[0]) setSelected(runs[0].run_id); }, [runs, selected]);

  const loadRun = useCallback(() => {
    if (selected) api<EvalRun>(`/eval/runs/${encodeURIComponent(selected)}`).then(setRun).catch(() => setRun(null));
  }, [selected]);
  useEffect(loadRun, [loadRun]);
  const running = run?.status === "running" || runs.some((r) => r.status === "running");
  useEffect(() => {
    if (!running) return;
    const t = setInterval(() => { loadRun(); loadRuns(); }, 3000);
    return () => clearInterval(t);
  }, [running, loadRun, loadRuns]);
  useEffect(() => setEst(null), [dataset, engines, n, maxItems]);

  const params = () => ({ dataset, engines, n, max_items: maxItems, style, ...(choice ?? {}) });
  const task = opts?.datasets.find((d) => d.id === dataset)?.task ?? "qa";

  async function estimate() {
    try { setEst(await api<EvalEstimate>("/eval/estimate", { method: "POST", json: params() })); }
    catch (e) { toast(e instanceof ApiError ? e.message : "Estimate failed", "danger"); }
  }

  async function start() {
    const e = est ?? await api<EvalEstimate>("/eval/estimate", { method: "POST", json: params() }).catch(() => null);
    if (e && !confirm(`This run makes about ${e.calls.toLocaleString()} model calls (~${e.tokens.toLocaleString()} tokens, ` +
      `≈ ${e.groq_days} days of one free Groq model). It uses your API quota. Start?`)) return;
    setBusy(true);
    try {
      const { run_id } = await api<{ run_id: string }>("/eval/runs", { method: "POST", json: params() });
      setSelected(run_id);
      toast("Evaluation started. You can keep using the app.", "ok");
      setTimeout(() => { loadRuns(); loadRun(); }, 600);
    } catch (err) {
      toast(err instanceof ApiError ? err.message : "Could not start", "danger");
    } finally { setBusy(false); }
  }

  const toggle = (id: string) => setEngines((es) => es.includes(id) ? es.filter((x) => x !== id) : [...es, id]);
  const field = "h-9 w-full rounded-lg border border-line bg-bg px-2.5 text-[13px] focus:border-muted focus:outline-none";

  return (
    <div className="mx-auto w-full max-w-5xl px-4 py-6">
      <button onClick={onBack} className="mb-4 inline-flex items-center gap-1.5 text-[13px] text-muted hover:text-fg cursor-pointer">
        <ArrowLeft className="size-4" /> Back to chat
      </button>
      <h1 className="text-xl font-semibold">Evaluation</h1>
      <p className="mt-1 max-w-2xl text-[14px] text-muted">
        Benchmark Rsum, ChainRsum variants and baselines on a dataset. Runs continue in the background, resume after
        interruptions, and use your free-tier quota, so check the estimate first.
      </p>

      <div className="mt-6 grid gap-6 lg:grid-cols-[340px_1fr]">
        {/* ------------------------------------------------ new run */}
        <section className="h-fit rounded-xl border border-line p-4">
          <h2 className="mb-3 text-[14px] font-medium">New run</h2>
          <label className="mb-3 block space-y-1">
            <span className="text-[12px] text-muted">Dataset</span>
            <select value={dataset} onChange={(e) => setDataset(e.target.value)} className={field}>
              {opts?.datasets.map((d) => (
                <option key={d.id} value={d.id} disabled={!d.available}>{d.label}{d.available ? "" : " (not downloaded)"}</option>
              ))}
            </select>
          </label>
          <div className="mb-3 grid grid-cols-2 gap-2">
            <label className="space-y-1">
              <span className="text-[12px] text-muted">{task === "qa" ? "Conversations" : "Dialogues"}</span>
              <input type="number" min={1} max={1000} value={n} onChange={(e) => setN(Math.max(1, +e.target.value))} className={field} />
            </label>
            <label className="space-y-1">
              <span className="text-[12px] text-muted">{task === "qa" ? "Questions each" : "Replies each"} (0 = all)</span>
              <input type="number" min={0} value={maxItems} onChange={(e) => setMaxItems(Math.max(0, +e.target.value))} className={field} />
            </label>
          </div>
          <fieldset className="mb-3">
            <legend className="mb-1 text-[12px] text-muted">Engines</legend>
            <div className="max-h-56 space-y-0.5 overflow-y-auto scroll-thin rounded-lg border border-line p-1.5">
              {opts?.engines.map((e) => (
                <label key={e.id} className="flex cursor-pointer items-center gap-2 rounded-md px-1.5 py-1 text-[13px] hover:bg-panel-2">
                  <input type="checkbox" checked={engines.includes(e.id)} onChange={() => toggle(e.id)} className="accent-[var(--accent)]" />
                  {e.label}
                </label>
              ))}
            </div>
          </fieldset>
          <label className="mb-3 block space-y-1">
            <span className="text-[12px] text-muted">Reply style</span>
            <select value={style} onChange={(e) => setStyle(e.target.value as "paper" | "chat")} className={field}>
              <option value="paper">Paper prompts (verbatim)</option>
              <option value="chat">Chat style (short replies)</option>
            </select>
          </label>
          <p className="mb-3 text-[12px] text-muted">
            Model: <span className="font-mono text-fg">{choice ? `${choice.provider}/${choice.model}` : "default"}</span>{" "}
            (change it in the model picker)
          </p>
          {est && (
            <div className="mb-3 rounded-lg bg-panel px-3 py-2 text-[12.5px]">
              ≈ <b>{est.calls.toLocaleString()}</b> calls · <b>{est.tokens.toLocaleString()}</b> tokens ·{" "}
              <b>{est.groq_days}</b> days of one free Groq model
              <div className="mt-0.5 text-[11.5px] text-muted">{est.samples} samples × {est.items} items per engine (rough estimate)</div>
            </div>
          )}
          <div className="flex gap-2">
            <Button size="sm" onClick={estimate} disabled={!engines.length}><Calculator className="size-4" /> Estimate</Button>
            <Button size="sm" variant="primary" onClick={start} loading={busy} disabled={!engines.length || !!opts?.active}>
              <Play className="size-4" /> Start run
            </Button>
          </div>
          {opts?.active && <p className="mt-2 text-[12px] text-muted">A run is in progress; one run at a time.</p>}
        </section>

        {/* ------------------------------------------------ runs + results */}
        <section className="min-w-0 space-y-4">
          <div className="rounded-xl border border-line">
            <div className="border-b border-line px-4 py-2.5 text-[14px] font-medium">Runs</div>
            {!runs.length && <p className="px-4 py-6 text-[13px] text-muted">No runs yet.</p>}
            <ul className="max-h-64 overflow-y-auto scroll-thin">
              {runs.map((r) => (
                <li key={r.run_id}>
                  <button onClick={() => setSelected(r.run_id)}
                    className={cx("flex w-full items-center gap-3 px-4 py-2 text-left cursor-pointer", r.run_id === selected ? "bg-panel-2" : "hover:bg-panel")}>
                    <span className="min-w-0 flex-1">
                      <span className="block truncate font-mono text-[12px]">{r.run_id}</span>
                      <span className="text-[11.5px] text-muted">{r.dataset} · {r.engines.map(engineLabel).join(", ")}</span>
                    </span>
                    {r.total ? <Progress done={r.done ?? 0} total={r.total} small /> : null}
                    <Badge tone={STATUS_TONE[r.status] ?? "neutral"}>{r.status}</Badge>
                  </button>
                </li>
              ))}
            </ul>
          </div>
          {run && <RunView run={run} onStop={async () => {
            await api(`/eval/runs/${encodeURIComponent(run.run_id)}/stop`, { method: "POST" }).catch(() => {});
            toast("Stopping after the current item…", "neutral");
          }} />}
        </section>
      </div>
    </div>
  );
}

function Progress({ done, total, small }: { done: number; total: number; small?: boolean }) {
  const pct = Math.min(100, Math.round((100 * done) / Math.max(1, total)));
  return (
    <span className={cx("flex items-center gap-2", small ? "w-28" : "w-full")} title={`${done} of ${total} items`}>
      <span className="h-1.5 flex-1 rounded-full bg-panel-2">
        <span className="block h-1.5 rounded-full bg-accent" style={{ width: `${pct}%` }} />
      </span>
      <span className="w-9 text-right font-mono text-[11px] text-muted">{pct}%</span>
    </span>
  );
}

function RunView({ run, onStop }: { run: EvalRun; onStop: () => void }) {
  const s = run.summary;
  return (
    <div className="rounded-xl border border-line p-4">
      <div className="mb-3 flex flex-wrap items-center gap-2">
        <h2 className="min-w-0 flex-1 truncate font-mono text-[13px]">{run.run_id}</h2>
        <Badge tone={STATUS_TONE[run.status] ?? "neutral"}>{run.status}</Badge>
        {run.status === "running" && <Button size="sm" onClick={onStop}><Square className="size-3.5" /> Stop</Button>}
        {s && Object.keys(s.engines).length > 0 && (
          <a href={`/api/eval/runs/${encodeURIComponent(run.run_id)}/predictions.csv`}
            className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-line px-2.5 text-[13px] hover:bg-panel-2">
            <Download className="size-4" /> CSV
          </a>
        )}
      </div>
      <p className="mb-3 text-[12px] text-muted">{run.dataset} · model <span className="font-mono">{run.model}</span></p>
      {run.total ? <div className="mb-4"><Progress done={run.done ?? 0} total={run.total} /></div> : null}
      {run.status === "quota" && (
        <p className="mb-3 rounded-lg bg-panel px-3 py-2 text-[12.5px]">
          Paused: the model's daily free limit was reached. Start the same settings again later to resume.
        </p>
      )}
      {run.progress?.error && <p className="mb-3 text-[12.5px] text-danger">{run.progress.error}</p>}
      {!s || !Object.keys(s.engines).length ? (
        <div className="flex items-center gap-2 text-[13px] text-muted">
          {run.status === "running" ? <><Spinner /> Results appear when the run finishes (or is stopped).</> : "No results."}
        </div>
      ) : <Results s={s} />}
      {run.log && run.log.length > 0 && run.status !== "done" && (
        <details className="mt-4">
          <summary className="cursor-pointer text-[12px] text-muted">Log</summary>
          <pre className="mt-2 max-h-48 overflow-auto scroll-thin rounded-lg bg-panel p-2 font-mono text-[11px]">{run.log.join("\n")}</pre>
        </details>
      )}
    </div>
  );
}

function Results({ s }: { s: RunSummary }) {
  const engines = Object.entries(s.engines);
  const mainLabel = s.task === "qa" ? "Accuracy %" : "F1";
  const main = (m: EngineResult) => (s.task === "qa" ? m.accuracy : (m.f1 as CI));
  const cats = s.task === "qa" ? [...new Set(engines.flatMap(([, m]) => Object.keys(m.by_category ?? {})))].sort() : [];
  const th = "px-2 py-1.5 text-left font-medium text-muted";
  const td = "px-2 py-1.5 font-mono";
  return (
    <div className="space-y-5">
      <div className="grid gap-4 md:grid-cols-2">
        <BarChart title={`${mainLabel} (95% CI)`} unit=""
          rows={engines.map(([e, m]) => ({ label: engineLabel(e), value: main(m)?.mean ?? 0, lo: main(m)?.ci[0], hi: main(m)?.ci[1] }))} />
        <BarChart title="Memory tokens injected per reply" unit=" tok"
          rows={engines.map(([e, m]) => ({ label: engineLabel(e), value: m.avg_memory_tokens }))} />
      </div>
      <div className="overflow-x-auto">
        <table className="w-full text-[12.5px]">
          <thead><tr className="border-b border-line">
            <th className={th}>Engine</th><th className={th}>n</th><th className={th}>{mainLabel} [95% CI]</th>
            {s.task === "qa" ? <><th className={th}>EM</th><th className={th}>F1</th></> : <><th className={th}>BLEU-1</th><th className={th}>BLEU-2</th></>}
            <th className={th}>LLM calls</th><th className={th}>Prompt tok</th>
          </tr></thead>
          <tbody>{engines.map(([e, m]) => {
            const v = main(m);
            return (
              <tr key={e} className="border-b border-line">
                <td className="px-2 py-1.5">{engineLabel(e)}</td><td className={td}>{m.n}</td>
                <td className={td}>{v ? `${v.mean.toFixed(2)} [${v.ci[0].toFixed(2)}, ${v.ci[1].toFixed(2)}]` : "-"}</td>
                {s.task === "qa" ? <><td className={td}>{m.em?.toFixed(2)}</td><td className={td}>{mean(m.f1).toFixed(2)}</td></>
                  : <><td className={td}>{m.bleu1?.toFixed(2)}</td><td className={td}>{m.bleu2?.toFixed(2)}</td></>}
                <td className={td}>{m.avg_llm_calls.toFixed(2)}</td><td className={td}>{m.avg_prompt_tokens.toFixed(0)}</td>
              </tr>
            );
          })}</tbody>
        </table>
      </div>
      {cats.length > 0 && (
        <div className="overflow-x-auto">
          <h3 className="mb-1 text-[13px] font-medium">Accuracy by question type</h3>
          <table className="w-full text-[12.5px]">
            <thead><tr className="border-b border-line"><th className={th}>Type</th>
              {engines.map(([e]) => <th key={e} className={th}>{engineLabel(e)}</th>)}</tr></thead>
            <tbody>{cats.map((c) => (
              <tr key={c} className="border-b border-line"><td className="px-2 py-1.5">{c}</td>
                {engines.map(([e, m]) => {
                  const b = m.by_category?.[c];
                  return <td key={e} className={td}>{b?.accuracy ? `${b.accuracy.mean.toFixed(1)} (n=${b.n})` : "-"}</td>;
                })}</tr>
            ))}</tbody>
          </table>
        </div>
      )}
      {s.task === "qa" && (
        <div className="overflow-x-auto">
          <h3 className="mb-1 text-[13px] font-medium">Retrieval</h3>
          <table className="w-full text-[12.5px]">
            <thead><tr className="border-b border-line"><th className={th}>Engine</th><th className={th}>Evidence hit %</th>
              <th className={th}>Evidence reach %</th><th className={th}>No memory %</th><th className={th}>Items</th></tr></thead>
            <tbody>{engines.map(([e, m]) => (
              <tr key={e} className="border-b border-line"><td className="px-2 py-1.5">{engineLabel(e)}</td>
                <td className={td}>{m.retrieval?.evidence_hit ?? "-"}</td><td className={td}>{m.retrieval?.evidence_reach ?? "-"}</td>
                <td className={td}>{m.retrieval?.no_memory_pct ?? "-"}</td><td className={td}>{m.retrieval?.avg_items_retrieved ?? "-"}</td></tr>
            ))}</tbody>
          </table>
        </div>
      )}
      {s.pairwise.length > 0 && (
        <div className="overflow-x-auto">
          <h3 className="mb-1 text-[13px] font-medium">Is the difference real? (paired, 95% CI)</h3>
          <table className="w-full text-[12.5px]">
            <thead><tr className="border-b border-line"><th className={th}>A − B</th><th className={th}>Difference</th>
              <th className={th}>95% CI</th><th className={th}>Items</th><th className={th}>Significant</th></tr></thead>
            <tbody>{s.pairwise.map((p) => (
              <tr key={p.a + p.b} className="border-b border-line">
                <td className="px-2 py-1.5">{engineLabel(p.a)} − {engineLabel(p.b)}</td>
                <td className={td}>{p.diff > 0 ? "+" : ""}{p.diff.toFixed(2)}</td>
                <td className={td}>[{p.ci[0].toFixed(2)}, {p.ci[1].toFixed(2)}]</td><td className={td}>{p.n}</td>
                <td className="px-2 py-1.5">{p.significant ? <Badge tone="ok">yes</Badge> : <Badge>no</Badge>}</td>
              </tr>
            ))}</tbody>
          </table>
        </div>
      )}
      {s.errors > 0 && <p className="text-[12px] text-danger">{s.errors} items failed with errors (see CSV).</p>}
    </div>
  );
}

/** Single-series horizontal bars: one hue (accent), direct value labels, optional CI whisker,
 *  hover tooltip. The table above/below is the accessible view of the same numbers. */
function BarChart({ title, rows, unit }: {
  title: string; unit: string; rows: { label: string; value: number; lo?: number; hi?: number }[];
}) {
  const [hover, setHover] = useState<number | null>(null);
  const max = Math.max(1e-9, ...rows.map((r) => Math.max(r.value, r.hi ?? 0)));
  const pct = (v: number) => `${(Math.max(0, v) / max) * 100}%`;
  return (
    <figure className="rounded-lg border border-line p-3">
      <figcaption className="mb-2 text-[12.5px] font-medium">{title}</figcaption>
      <div className="space-y-2">
        {rows.map((r, i) => (
          <div key={r.label} className="relative" onMouseEnter={() => setHover(i)} onMouseLeave={() => setHover(null)}>
            <div className="mb-0.5 flex justify-between text-[11.5px]">
              <span className="truncate text-fg">{r.label}</span>
              <span className="font-mono text-muted">{r.value.toFixed(1)}{unit}</span>
            </div>
            <div className="relative h-3.5 py-0.5">
              <div className="absolute inset-y-0.5 left-0 right-0 rounded-[4px] bg-panel-2" />
              <div className={cx("absolute inset-y-0.5 left-0 rounded-r-[4px] bg-accent transition-opacity", hover !== null && hover !== i && "opacity-50")}
                style={{ width: pct(r.value) }} />
              {r.lo !== undefined && r.hi !== undefined && (
                <div className="absolute top-1/2 h-0.5 -translate-y-1/2 bg-fg" style={{ left: pct(r.lo), width: `calc(${pct(r.hi)} - ${pct(r.lo)})` }}>
                  <span className="absolute -top-1 left-0 h-2.5 w-0.5 bg-fg" /><span className="absolute -top-1 right-0 h-2.5 w-0.5 bg-fg" />
                </div>
              )}
            </div>
            {hover === i && (
              <div className="pointer-events-none absolute right-0 top-0 z-10 -translate-y-full rounded-md border border-line bg-bg px-2 py-1 text-[11.5px] shadow-sm">
                <b>{r.label}</b>: {r.value.toFixed(2)}{unit}
                {r.lo !== undefined && r.hi !== undefined && <> · 95% CI {r.lo.toFixed(2)}–{r.hi.toFixed(2)}</>}
              </div>
            )}
          </div>
        ))}
      </div>
    </figure>
  );
}
