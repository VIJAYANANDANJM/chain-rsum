import { ChevronDown } from "lucide-react";
import { useEffect, useState } from "react";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { api } from "../lib/api";
import type { StatsView as Stats, TraceDetail, WriteLog } from "../lib/types";
import { cx, engineLabel, parseUtc } from "../lib/util";
import { Badge, Spinner } from "./ui";

const md =
  "prose prose-chat max-w-none text-[12px] [&_p]:my-1 [&_li]:my-0 [&_ol]:my-1 [&_ul]:my-1 [&_h1]:text-[13px] [&_h2]:text-[13px] [&_h3]:text-[12px]";

function time(s: string) {
  return parseUtc(s).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
}

function WriteEvent({ e }: { e: TraceDetail }) {
  switch (e.type) {
    case "session_received":
      return <div className="text-[12px] text-muted">Session received · {String(e.turns ?? 0)} turns</div>;
    case "facts_extracted": {
      const facts = e.facts ?? [];
      return (
        <div>
          <div className="text-[12px] font-medium">
            Facts extracted (P_cat) {e.parse_ok === false && <Badge tone="warn">fallback: none</Badge>}
          </div>
          {facts.length ? (
            <ul className="mt-1 space-y-0.5 text-[12px]">
              {facts.map((f, i) => (
                <li key={i}>
                  <Badge>{f.category}</Badge> <span className="text-muted">({f.speaker})</span> {f.fact}
                </li>
              ))}
            </ul>
          ) : (
            <div className="text-[12px] text-muted">No durable facts in this session.</div>
          )}
        </div>
      );
    }
    case "category_assigned": {
      const sim = typeof e.similarity === "number" ? e.similarity.toFixed(2) : null;
      const action = String(e.action ?? "");
      return (
        <div className="text-[12px]">
          “{String(e.label ?? "")}” → <b>{String(e.assigned_to ?? "")}</b>{" "}
          <Badge tone={action === "created" ? "ok" : action === "merged" || action === "routed" ? "warn" : "neutral"}>
            {action === "existing"
              ? "existing category"
              : action === "merged"
                ? `merged · cos ${sim} ≥ γ ${e.gamma}`
                : action === "routed"
                  ? `routed to subtopic (${String(e.via)} was split)`
                  : `new chain${sim ? ` · nearest ${String(e.nearest)} ${sim} < γ ${e.gamma}` : ""}`}
          </Badge>
        </div>
      );
    }
    case "node_created":
      return (
        <div className="rounded-md border border-store-line/40 bg-store px-2 py-1.5 text-[12px]">
          <div className="font-medium">New version {String(e.node_id ?? "").replace("#", " v")}</div>
          <div className="mt-0.5">{String(e.text ?? "")}</div>
          {typeof e.delta === "string" && e.delta && e.delta !== "initial version" && (
            <div className="mt-1 line-clamp-2 text-muted" title={e.delta}>
              Changed: {e.delta}
            </div>
          )}
        </div>
      );
    case "split_check":
      return (
        <div className="text-[12px]">
          <span className="font-medium">Split check (P_split)</span> · {String(e.category)} v{String(e.version)} is
          full ({String(e.sentences)} sentences) →{" "}
          {e.split ? (
            <Badge tone="warn">split into {(e.subtopics ?? []).join(", ")}</Badge>
          ) : (
            <Badge>one topic, keep</Badge>
          )}
        </div>
      );
    case "category_split":
      return (
        <div className="rounded-md border border-ours-line/40 bg-ours px-2 py-1.5 text-[12px]">
          <div className="font-medium">{String(e.category)} split into subtopics</div>
          <div className="text-muted">
            {(e.children ?? []).join(" · ")} — each starts from the parent's own sentences; {String(e.category)}{" "}
            keeps its history.
          </div>
        </div>
      );
    case "category_merged":
      return (
        <div className="text-[12px]">
          <span className="font-medium">Merged</span> {String(e.source)} into {String(e.into)}{" "}
          <Badge>cos {Number(e.similarity ?? 0).toFixed(2)}</Badge>
        </div>
      );
    case "node_skipped":
      return (
        <div className="text-[12px] text-danger">
          Skipped {String(e.category ?? "category")}: {String(e.reason ?? "error")}
        </div>
      );
    case "memory_updated":
      return (
        <div className="rounded-md border border-rsum-line/40 bg-rsum px-2 py-1.5 text-[12px]">
          <div className="font-medium">Global summary rewritten (old version replaced)</div>
          <div className={cx(md, "mt-1 max-h-40 overflow-y-auto scroll-thin")}>
            <Markdown remarkPlugins={[remarkGfm]}>{String(e.after ?? "")}</Markdown>
          </div>
        </div>
      );
    default:
      return null;
  }
}

/** Recent memory writes (End session / preset / Live auto-write) with their full trace. */
export function WritesView({ profileId, refreshKey }: { profileId: string | null; refreshKey: number }) {
  const [logs, setLogs] = useState<WriteLog[] | null>(null);
  const [open, setOpen] = useState<number | null>(null);

  useEffect(() => {
    if (!profileId) return;
    api<WriteLog[]>(`/write-logs?profile_id=${encodeURIComponent(profileId)}&limit=20`)
      .then((l) => {
        setLogs(l);
        setOpen((o) => (o && l.some((x) => x.id === o) ? o : l.find((x) => x.engine === "chainrsum")?.id ?? l[0]?.id ?? null));
      })
      .catch(() => setLogs([]));
  }, [profileId, refreshKey]);

  if (!logs) return <Spinner />;
  if (!logs.length) {
    return (
      <p className="text-[13px] text-muted">
        No memory writes yet. End a session to see how facts are extracted and stored.
      </p>
    );
  }
  return (
    <ol className="space-y-2">
      {logs.map((l) => (
        <li key={l.id} className="rounded-xl border border-line bg-bg">
          <button
            onClick={() => setOpen(open === l.id ? null : l.id)}
            className="flex w-full items-center gap-2 px-3 py-2 text-left cursor-pointer"
          >
            <span className={cx("size-2 shrink-0 rounded-full", l.engine === "rsum" ? "bg-rsum-line" : "bg-ours-line")} />
            <span className="min-w-0 flex-1">
              <span className="block truncate text-[12.5px] font-medium">{l.chat_title ?? "deleted chat"}</span>
              <span className="text-[11px] text-muted">
                {engineLabel(l.engine)} · {l.session_id} · {time(l.created_at)}
              </span>
            </span>
            {l.status === "error" && <Badge tone="danger">error</Badge>}
            <ChevronDown className={cx("size-3.5 text-muted transition-transform", open === l.id && "rotate-180")} />
          </button>
          {open === l.id && (
            <div className="space-y-2 border-t border-line px-3 py-2">
              {l.events.map((e, i) => (
                <WriteEvent key={i} e={e} />
              ))}
            </div>
          )}
        </li>
      ))}
    </ol>
  );
}

/** Per-engine efficiency for this sandbox. */
export function StatsView({ profileId, refreshKey }: { profileId: string | null; refreshKey: number }) {
  const [stats, setStats] = useState<Stats | null>(null);

  useEffect(() => {
    if (!profileId) return;
    api<Stats>(`/stats?profile_id=${encodeURIComponent(profileId)}`)
      .then(setStats)
      .catch(() => setStats(null));
  }, [profileId, refreshKey]);

  if (!stats) return <Spinner />;
  if (!stats.engines.length) return <p className="text-[13px] text-muted">No replies yet in this sandbox.</p>;

  const maxTok = Math.max(1, ...stats.engines.map((e) => e.avg_memory_tokens));
  const rows: [string, (e: Stats["engines"][number]) => string][] = [
    ["Replies", (e) => String(e.replies)],
    ["LLM calls / reply", (e) => e.avg_llm_calls.toFixed(2)],
    ["Prompt tokens / reply", (e) => e.avg_prompt_tokens.toFixed(0)],
    ["Latency / reply", (e) => `${(e.avg_latency_ms / 1000).toFixed(1)} s`],
    ["Served from cache", (e) => `${Math.round(e.cached_share * 100)}%`],
  ];

  return (
    <div className="space-y-4">
      <section>
        <h3 className="mb-2 text-[12px] font-medium text-muted">Memory tokens injected per reply (avg)</h3>
        <div className="space-y-2">
          {stats.engines.map((e) => (
            <div key={e.engine}>
              <div className="mb-0.5 flex justify-between text-[12px]">
                <span>{engineLabel(e.engine)}</span>
                <span className="font-mono">{e.avg_memory_tokens.toFixed(0)}</span>
              </div>
              <div className="h-2 rounded-full bg-panel-2">
                <div
                  className={cx("h-2 rounded-full", e.engine.startsWith("rsum") ? "bg-rsum-line" : "bg-ours-line")}
                  style={{ width: `${(e.avg_memory_tokens / maxTok) * 100}%` }}
                />
              </div>
            </div>
          ))}
        </div>
      </section>
      <table className="w-full text-[12px]">
        <thead>
          <tr className="text-left text-muted">
            <th className="py-1 font-medium" />
            {stats.engines.map((e) => (
              <th key={e.engine} className="py-1 text-right font-medium">
                {engineLabel(e.engine)}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map(([label, f]) => (
            <tr key={label} className="border-t border-line">
              <td className="py-1.5 text-muted">{label}</td>
              {stats.engines.map((e) => (
                <td key={e.engine} className="py-1.5 text-right font-mono">
                  {f(e)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="text-[11px] text-muted">
        Live numbers from this sandbox's chats, for illustration. Benchmark results come from the Evaluation page.
      </p>
    </div>
  );
}

