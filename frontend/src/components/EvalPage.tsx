import { ArrowLeft, Calculator, Cpu, Download, Play, Square } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { api, ApiError } from "../lib/api";
import type {
  EngineResult, EvalEstimate, EvalOptions, EvalRun, LocalJudgeStatus, ModelChoice, RunSummary,
} from "../lib/types";
import { cx, engineLabel } from "../lib/util";
import { Badge, Button, Spinner } from "./ui";

const STATUS_TONE: Record<string, "ok" | "warn" | "danger" | "neutral" | "accent"> = {
  done: "ok",
  running: "accent",
  stopped: "neutral",
  quota: "warn",
  error: "danger",
  unknown: "neutral",
};

const fmtNum = (v: number | null | undefined, d = 2, suffix = "") =>
  v === null || v === undefined ? "N/A" : `${v.toFixed(d)}${suffix}`;

/** Lab "Evaluation" page: configure, estimate, run and read benchmark runs. */
export function EvalPage({
  choice,
  onBack,
  toast,
}: {
  choice: ModelChoice | null;
  onBack: () => void;
  toast: (t: string, tone?: "ok" | "danger" | "neutral") => void;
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
  const [localJudge, setLocalJudge] = useState<LocalJudgeStatus | null>(null);
  const [distilling, setDistilling] = useState(false);

  const loadRuns = useCallback(() => {
    api<EvalRun[]>("/eval/runs").then(setRuns).catch(() => {});
  }, []);

  const loadLocalJudge = useCallback(() => {
    api<LocalJudgeStatus>("/eval/local-judge").then(setLocalJudge).catch(() => {});
  }, []);

  useEffect(() => {
    api<EvalOptions>("/eval/options")
      .then(setOpts)
      .catch(() => toast("Could not load evaluation options.", "danger"));
    loadRuns();
    loadLocalJudge();
  }, [loadRuns, loadLocalJudge, toast]);

  useEffect(() => {
    if (!selected && runs[0]) setSelected(runs[0].run_id);
  }, [runs, selected]);

  const loadRun = useCallback(() => {
    if (selected) {
      api<EvalRun>(`/eval/runs/${encodeURIComponent(selected)}`)
        .then(setRun)
        .catch(() => setRun(null));
    }
  }, [selected]);

  useEffect(loadRun, [loadRun]);

  const running = run?.status === "running" || runs.some((r) => r.status === "running");
  useEffect(() => {
    if (!running) return;
    const t = setInterval(() => {
      loadRun();
      loadRuns();
    }, 2500);
    return () => clearInterval(t);
  }, [running, loadRun, loadRuns]);

  useEffect(() => setEst(null), [dataset, engines, n, maxItems]);

  const params = () => ({ dataset, engines, n, max_items: maxItems, style, ...(choice ?? {}) });
  const task = opts?.datasets.find((d) => d.id === dataset)?.task ?? "qa";

  async function estimate() {
    try {
      setEst(await api<EvalEstimate>("/eval/estimate", { method: "POST", json: params() }));
    } catch (e) {
      toast(e instanceof ApiError ? e.message : "Estimate failed", "danger");
    }
  }

  async function start() {
    const e = est ?? (await api<EvalEstimate>("/eval/estimate", { method: "POST", json: params() }).catch(() => null));
    if (
      e &&
      !confirm(
        `This run makes about ${e.calls.toLocaleString()} model calls (~${e.tokens.toLocaleString()} tokens, ` +
          `≈ ${e.groq_days} days of one free Groq model). It uses your API quota. Start?`,
      )
    ) {
      return;
    }
    setBusy(true);
    try {
      const { run_id } = await api<{ run_id: string }>("/eval/runs", { method: "POST", json: params() });
      setSelected(run_id);
      toast("Evaluation started. You can keep using the app.", "ok");
      setTimeout(() => {
        loadRuns();
        loadRun();
      }, 600);
    } catch (err) {
      toast(err instanceof ApiError ? err.message : "Could not start", "danger");
    } finally {
      setBusy(false);
    }
  }

  const toggle = (id: string) => setEngines((es) => (es.includes(id) ? es.filter((x) => x !== id) : [...es, id]));
  const field = "h-9 w-full rounded-lg border border-line bg-bg px-2.5 text-[13px] focus:border-accent focus:outline-none";

  async function distill() {
    setDistilling(true);
    try {
      const next = await api<LocalJudgeStatus>("/eval/local-judge/distill", { method: "POST" });
      setLocalJudge(next);
      toast(`Distilled local judge from ${next.trained_on_rows ?? 0} teacher rows.`, "ok");
    } catch (err) {
      toast(err instanceof ApiError ? err.message : "Could not distill local judge", "danger");
    } finally {
      setDistilling(false);
    }
  }

  return (
    <div className="mx-auto w-full max-w-5xl px-4 py-6">
      <button
        onClick={onBack}
        className="mb-4 inline-flex items-center gap-1.5 text-[13px] text-muted hover:text-fg cursor-pointer"
      >
        <ArrowLeft className="size-4" /> Back to chat
      </button>
      <h1 className="font-serif text-[26px] font-normal tracking-[-0.015em]">Evaluation Suite</h1>
      <p className="mt-1 max-w-2xl text-[13.5px] text-muted">
        Benchmark Rsum, ChainRsum variants, BM25 and Flat-RAG on standard and synthetic benchmarks. Runs execute
        in the background, resume across interruptions, and report paired statistics.
      </p>

      {localJudge && (
        <div className="mt-4 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-line bg-elevated px-4 py-3 shadow-[var(--shadow-xs)]">
          <div className="min-w-0 space-y-0.5">
            <div className="flex items-center gap-2 text-[13px] font-semibold">
              <Cpu className="size-4 text-accent" />
              <span>Distilled Local Judge (<code className="font-mono text-[12px]">judge_log</code>)</span>
              <Badge tone={localJudge.trained ? "ok" : "neutral"}>
                {localJudge.trained ? "ready" : "not trained"}
              </Badge>
            </div>
            <p className="text-[12px] text-muted">
              Logged teacher calls: <span className="font-mono text-fg">{localJudge.log_counts.total}</span>{" "}
              (P_sel {localJudge.log_counts.P_sel} · P_suf {localJudge.log_counts.P_suf} · P_nbr {localJudge.log_counts.P_nbr})
              {localJudge.trained && localJudge.heads && (
                <>
                  {" · "}Agreement:{" "}
                  {Object.entries(localJudge.heads)
                    .map(([k, h]) => `${k} ${h.accuracy.toFixed(0)}%`)
                    .join(" · ")}
                </>
              )}
            </p>
          </div>
          <Button
            size="sm"
            variant="secondary"
            onClick={distill}
            loading={distilling}
            disabled={localJudge.log_counts.total < 2}
          >
            Distill from judge_log
          </Button>
        </div>
      )}

      <div className="mt-6 grid gap-6 lg:grid-cols-[340px_1fr]">
        {/* New run configuration */}
        <section className="h-fit rounded-xl border border-line bg-elevated p-4 shadow-[var(--shadow-xs)]">
          <h2 className="mb-3 text-[14px] font-semibold">New run</h2>
          <label className="mb-3 block space-y-1">
            <span className="text-[12px] text-muted">Dataset</span>
            <select value={dataset} onChange={(e) => setDataset(e.target.value)} className={field}>
              {opts?.datasets.map((d) => (
                <option key={d.id} value={d.id} disabled={!d.available}>
                  {d.label}
                  {d.available ? "" : " (not downloaded)"}
                </option>
              ))}
            </select>
          </label>
          <div className="mb-3 grid grid-cols-2 gap-2">
            <label className="space-y-1">
              <span className="text-[12px] text-muted">{task === "qa" ? "Conversations" : "Dialogues"}</span>
              <input
                type="number"
                min={1}
                max={1000}
                value={n}
                onChange={(e) => setN(Math.max(1, +e.target.value))}
                className={field}
              />
            </label>
            <label className="space-y-1">
              <span className="text-[12px] text-muted">{task === "qa" ? "Questions each" : "Replies each"} (0 = all)</span>
              <input
                type="number"
                min={0}
                value={maxItems}
                onChange={(e) => setMaxItems(Math.max(0, +e.target.value))}
                className={field}
              />
            </label>
          </div>
          <fieldset className="mb-3">
            <legend className="mb-1 text-[12px] text-muted">Engines</legend>
            <div className="max-h-56 space-y-0.5 overflow-y-auto scroll-thin rounded-lg border border-line bg-bg p-1.5">
              {opts?.engines.map((e) => (
                <label
                  key={e.id}
                  className="flex cursor-pointer items-center gap-2 rounded-md px-1.5 py-1 text-[12.5px] hover:bg-panel-2"
                >
                  <input
                    type="checkbox"
                    checked={engines.includes(e.id)}
                    onChange={() => toggle(e.id)}
                    className="accent-[var(--accent)]"
                  />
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
            Model: <span className="font-mono text-fg">{choice ? `${choice.provider}/${choice.model}` : "default"}</span>
          </p>
          {est && (
            <div className="mb-3 rounded-lg border border-line bg-panel px-3 py-2 text-[12px]">
              ≈ <b>{est.calls.toLocaleString()}</b> calls · <b>{est.tokens.toLocaleString()}</b> tokens ·{" "}
              <b>{est.groq_days}</b> days of one free Groq model
              <div className="mt-0.5 text-[11px] text-muted">
                {est.samples} samples × {est.items} items per engine (rough estimate)
              </div>
            </div>
          )}
          <div className="flex gap-2">
            <Button size="sm" onClick={estimate} disabled={!engines.length}>
              <Calculator className="size-4" /> Estimate
            </Button>
            <Button size="sm" variant="primary" onClick={start} loading={busy} disabled={!engines.length || !!opts?.active}>
              <Play className="size-4" /> Start run
            </Button>
          </div>
          {opts?.active && <p className="mt-2 text-[12px] text-muted">A run is in progress; one run at a time.</p>}
        </section>

        {/* Runs list + inspected report */}
        <section className="min-w-0 space-y-4">
          <div className="rounded-xl border border-line bg-elevated shadow-[var(--shadow-xs)]">
            <div className="border-b border-line px-4 py-2.5 text-[14px] font-semibold">Runs</div>
            {!runs.length && <p className="px-4 py-6 text-[13px] text-muted">No runs yet.</p>}
            <ul className="max-h-64 overflow-y-auto scroll-thin">
              {runs.map((r) => (
                <li key={r.run_id}>
                  <button
                    onClick={() => setSelected(r.run_id)}
                    className={cx(
                      "flex w-full items-center gap-3 px-4 py-2 text-left cursor-pointer",
                      r.run_id === selected ? "bg-panel-2" : "hover:bg-panel",
                    )}
                  >
                    <span className="min-w-0 flex-1">
                      <span className="block truncate font-mono text-[12px]">{r.run_id}</span>
                      <span className="text-[11.5px] text-muted">
                        {r.dataset} · {r.engines.map(engineLabel).join(", ")}
                      </span>
                    </span>
                    {r.total ? <Progress done={r.done ?? 0} total={r.total} small /> : null}
                    <Badge tone={STATUS_TONE[r.status] ?? "neutral"}>{r.status}</Badge>
                  </button>
                </li>
              ))}
            </ul>
          </div>

          {run && (
            <RunView
              run={run}
              onStop={async () => {
                await api(`/eval/runs/${encodeURIComponent(run.run_id)}/stop`, { method: "POST" }).catch(() => {});
                toast("Stopping after the current item…", "neutral");
              }}
            />
          )}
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
    <div className="rounded-xl border border-line bg-elevated p-4 shadow-[var(--shadow-xs)]">
      <div className="mb-3 flex flex-wrap items-center gap-2">
        <h2 className="min-w-0 flex-1 truncate font-mono text-[13px]">{run.run_id}</h2>
        <Badge tone={STATUS_TONE[run.status] ?? "neutral"}>{run.status}</Badge>
        {run.status === "running" && (
          <Button size="sm" onClick={onStop}>
            <Square className="size-3.5" /> Stop
          </Button>
        )}
        {s && Object.keys(s.engines).length > 0 && (
          <a
            href={`/api/eval/runs/${encodeURIComponent(run.run_id)}/predictions.csv`}
            className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-line bg-bg px-2.5 text-[12.5px] hover:bg-panel-2"
          >
            <Download className="size-3.5" /> CSV
          </a>
        )}
      </div>
      <p className="mb-3 text-[12px] text-muted">
        {run.dataset} · model <span className="font-mono text-fg">{run.model}</span>
      </p>
      {run.total ? (
        <div className="mb-4">
          <Progress done={run.done ?? 0} total={run.total} />
        </div>
      ) : null}
      {run.status === "quota" && (
        <p className="mb-3 rounded-lg border border-warn/30 bg-warn-soft px-3 py-2 text-[12.5px]">
          Paused: daily free limit reached. Re-run with the same ID/settings later to resume.
        </p>
      )}
      {run.progress?.error && <p className="mb-3 text-[12.5px] text-danger">{run.progress.error}</p>}
      {!s || !Object.keys(s.engines).length ? (
        <div className="flex items-center gap-2 text-[13px] text-muted">
          {run.status === "running" ? (
            <>
              <Spinner /> Results appear when the run finishes (or is stopped).
            </>
          ) : (
            "No results yet."
          )}
        </div>
      ) : (
        <Results s={s} />
      )}
      {run.log && run.log.length > 0 && run.status !== "done" && (
        <details className="mt-4">
          <summary className="cursor-pointer text-[12px] text-muted">Log</summary>
          <pre className="mt-2 max-h-48 overflow-auto scroll-thin rounded-lg border border-line bg-panel p-2 font-mono text-[11px]">
            {run.log.join("\n")}
          </pre>
        </details>
      )}
    </div>
  );
}

function Results({ s }: { s: RunSummary }) {
  const engines = Object.entries(s.engines);
  const isQA = s.task === "qa" || engines.some(([, m]) => !!m.qa);
  const hasRetrieval = engines.some(([, m]) => m.retrieval && m.retrieval.mrr !== null);
  const mainMetric = (m: EngineResult) => (isQA && m.qa ? m.qa.contains : m.f1 ?? 0);
  const cats = isQA
    ? [...new Set(engines.flatMap(([, m]) => Object.keys(m.qa?.by_category ?? {})))].sort()
    : [];
  const comps = Object.entries(s.stats_vs_baseline?.comparisons ?? {});

  const th = "px-2 py-1.5 text-left font-medium text-muted";
  const td = "px-2 py-1.5 font-mono";

  return (
    <div className="space-y-5">
      <div className="grid gap-4 md:grid-cols-2">
        <BarChart
          title={isQA ? "QA Contains Accuracy (%)" : "Token F1 (x100)"}
          unit={isQA ? "%" : ""}
          rows={engines.map(([e, m]) => ({ label: engineLabel(e), value: mainMetric(m) }))}
        />
        <BarChart
          title="Avg Memory Tokens Injected / Reply"
          unit=" tok"
          rows={engines.map(([e, m]) => ({ label: engineLabel(e), value: m.avg_memory_tokens ?? 0 }))}
        />
      </div>

      {/* Main Answer Quality & Efficiency Table */}
      <div className="overflow-x-auto">
        <table className="w-full text-[12.5px]">
          <thead>
            <tr className="border-b border-line">
              <th className={th}>Engine</th>
              <th className={th}>n</th>
              {isQA && (
                <>
                  <th className={th}>QA Contains %</th>
                  <th className={th}>QA EM %</th>
                </>
              )}
              <th className={th}>Token F1</th>
              <th className={th}>BLEU-1</th>
              <th className={th}>BLEU-2</th>
              <th className={th}>Mem Tok</th>
              <th className={th}>Calls/Reply</th>
              <th className={th}>Prompt Tok</th>
            </tr>
          </thead>
          <tbody>
            {engines.map(([e, m]) => (
              <tr key={e} className="border-b border-line">
                <td className="px-2 py-1.5 font-medium">{engineLabel(e)}</td>
                <td className={td}>{m.n}</td>
                {isQA && (
                  <>
                    <td className={td}>{fmtNum(m.qa?.contains, 1, "%")}</td>
                    <td className={td}>{fmtNum(m.qa?.em, 1, "%")}</td>
                  </>
                )}
                <td className={td}>{fmtNum(m.f1)}</td>
                <td className={td}>{fmtNum(m.bleu1)}</td>
                <td className={td}>{fmtNum(m.bleu2)}</td>
                <td className={td}>{fmtNum(m.avg_memory_tokens, 0)}</td>
                <td className={td}>{fmtNum(m.avg_llm_calls_per_reply, 2)}</td>
                <td className={td}>{fmtNum(m.avg_prompt_tokens_per_reply, 0)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* Retrieval Quality Table (Recall@K, MRR, NDCG@K) */}
      {hasRetrieval && (
        <div className="overflow-x-auto">
          <h3 className="mb-1.5 text-[13px] font-semibold">Retrieval Ranking Quality</h3>
          <table className="w-full text-[12.5px]">
            <thead>
              <tr className="border-b border-line">
                <th className={th}>Engine</th>
                <th className={th}>MRR</th>
                <th className={th}>Recall@1</th>
                <th className={th}>Recall@3</th>
                <th className={th}>Recall@5</th>
                <th className={th}>NDCG@1</th>
                <th className={th}>NDCG@3</th>
              </tr>
            </thead>
            <tbody>
              {engines.map(([e, m]) => {
                const r = m.retrieval;
                return (
                  <tr key={e} className="border-b border-line">
                    <td className="px-2 py-1.5">{engineLabel(e)}</td>
                    <td className={td}>{fmtNum(r?.mrr, 3)}</td>
                    <td className={td}>{fmtNum(r?.recall_at_k?.["1"], 3)}</td>
                    <td className={td}>{fmtNum(r?.recall_at_k?.["3"], 3)}</td>
                    <td className={td}>{fmtNum(r?.recall_at_k?.["5"], 3)}</td>
                    <td className={td}>{fmtNum(r?.ndcg_at_k?.["1"], 3)}</td>
                    <td className={td}>{fmtNum(r?.ndcg_at_k?.["3"], 3)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}

      {/* QA Category Breakdown */}
      {cats.length > 0 && (
        <div className="overflow-x-auto">
          <h3 className="mb-1.5 text-[13px] font-semibold">QA Contains (%) by Question Category</h3>
          <table className="w-full text-[12.5px]">
            <thead>
              <tr className="border-b border-line">
                <th className={th}>Category</th>
                {engines.map(([e]) => (
                  <th key={e} className={th}>
                    {engineLabel(e)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {cats.map((c) => (
                <tr key={c} className="border-b border-line">
                  <td className="px-2 py-1.5">{c}</td>
                  {engines.map(([e, m]) => {
                    const b = m.qa?.by_category?.[c];
                    return (
                      <td key={e} className={td}>
                        {b ? `${b.contains.toFixed(1)}% (n=${b.n})` : "N/A"}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {/* Paired Statistical Validation */}
      {comps.length > 0 && (
        <div className="overflow-x-auto">
          <h3 className="mb-1.5 text-[13px] font-semibold">
            Statistical Validation vs. {engineLabel(s.stats_vs_baseline?.baseline ?? "rsum")}
          </h3>
          <table className="w-full text-[12px]">
            <thead>
              <tr className="border-b border-line">
                <th className={th}>Engine</th>
                <th className={th}>Metric</th>
                <th className={th}>Diff (RI%)</th>
                <th className={th}>95% Boot CI</th>
                <th className={th}>p-value</th>
                <th className={th}>Sig@0.05</th>
              </tr>
            </thead>
            <tbody>
              {comps.flatMap(([eng, perM]) =>
                Object.entries(perM)
                  .filter(([k]) => ["f1", "qa_contains", "recall@3", "mrr", "memory_tokens"].includes(k))
                  .map(([mName, res]) => (
                    <tr key={`${eng}-${mName}`} className="border-b border-line">
                      <td className="px-2 py-1.5">{engineLabel(eng)}</td>
                      <td className={td}>{mName}</td>
                      <td className={td}>
                        {res.mean_diff != null ? `${res.mean_diff > 0 ? "+" : ""}${res.mean_diff.toFixed(2)}` : "N/A"}
                        {res.relative_improvement_pct != null
                          ? ` (${res.relative_improvement_pct > 0 ? "+" : ""}${res.relative_improvement_pct.toFixed(1)}%)`
                          : ""}
                      </td>
                      <td className={td}>
                        {res.ci_95_bootstrap
                          ? `[${res.ci_95_bootstrap[0].toFixed(2)}, ${res.ci_95_bootstrap[1].toFixed(2)}]`
                          : "N/A"}
                      </td>
                      <td className={td}>{res.p_value != null ? res.p_value.toFixed(4) : "N/A"}</td>
                      <td className="px-2 py-1.5">
                        {res.significant === null ? (
                          <Badge>N/A</Badge>
                        ) : res.significant ? (
                          <Badge tone={res.direction === "improved" ? "ok" : "danger"}>{res.direction}</Badge>
                        ) : (
                          <Badge>ns</Badge>
                        )}
                      </td>
                    </tr>
                  )),
              )}
            </tbody>
          </table>
        </div>
      )}

      {/* Optional LLM Judge Summary */}
      {s.judge && (
        <div className="rounded-lg border border-line bg-panel p-3 text-[12px]">
          <div className="mb-1 font-semibold">LLM Judge Summary</div>
          <pre className="overflow-auto font-mono text-[11px] text-muted">{JSON.stringify(s.judge, null, 2)}</pre>
        </div>
      )}
    </div>
  );
}

function BarChart({
  title,
  rows,
  unit,
}: {
  title: string;
  unit: string;
  rows: { label: string; value: number }[];
}) {
  const max = Math.max(1e-9, ...rows.map((r) => r.value));
  const pct = (v: number) => `${(Math.max(0, v) / max) * 100}%`;
  return (
    <figure className="rounded-lg border border-line bg-bg p-3">
      <figcaption className="mb-2 text-[12.5px] font-medium">{title}</figcaption>
      <div className="space-y-2">
        {rows.map((r) => (
          <div key={r.label}>
            <div className="mb-0.5 flex justify-between text-[11.5px]">
              <span className="truncate text-fg">{r.label}</span>
              <span className="font-mono text-muted">
                {r.value.toFixed(1)}
                {unit}
              </span>
            </div>
            <div className="relative h-2.5 overflow-hidden rounded-full bg-panel-2">
              <div className="h-full rounded-full bg-accent" style={{ width: pct(r.value) }} />
            </div>
          </div>
        ))}
      </div>
    </figure>
  );
}

