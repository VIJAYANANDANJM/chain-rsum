import type { MemoryView, Message, Node, TraceDetail, TraceEvent } from "./types";

export interface CategoryColor {
  label: string;
  hex: string;
  soft: string;
  border: string;
}

const CATEGORY_PALETTE: Record<string, CategoryColor> = {
  education: { label: "Education", hex: "#5B8DEF", soft: "rgba(91, 141, 239, 0.14)", border: "rgba(91, 141, 239, 0.40)" },
  career: { label: "Career", hex: "#34B88A", soft: "rgba(52, 184, 138, 0.14)", border: "rgba(52, 184, 138, 0.40)" },
  projects: { label: "Projects", hex: "#A78BFA", soft: "rgba(167, 139, 250, 0.15)", border: "rgba(167, 139, 250, 0.42)" },
  preferences: { label: "Preferences", hex: "#E5A54B", soft: "rgba(229, 165, 75, 0.14)", border: "rgba(229, 165, 75, 0.42)" },
  teal: { label: "General", hex: "#38BDF8", soft: "rgba(56, 189, 248, 0.14)", border: "rgba(56, 189, 248, 0.40)" },
};

/** Consistent semantic category colors matching Part 4.1 (Education=blue, Career=emerald, Projects=violet, Preferences=amber). */
export function categoryColor(name: string): CategoryColor {
  const n = name.toLowerCase();
  if (/edu|school|college|univ|cgpa|gpa|degree|study|course|exam/.test(n)) return CATEGORY_PALETTE.education;
  if (/work|job|career|occupation|company|bank|office|role|intern|salary/.test(n)) return CATEGORY_PALETTE.career;
  if (/proj|code|tech|app|build|research|skill|hobby|hobbies|interest/.test(n)) return CATEGORY_PALETTE.projects;
  if (/pref|diet|food|health|fit|habit|routine|sport|meal|lifestyle|music/.test(n)) return CATEGORY_PALETTE.preferences;
  const fallback = [CATEGORY_PALETTE.education, CATEGORY_PALETTE.career, CATEGORY_PALETTE.projects, CATEGORY_PALETTE.preferences, CATEGORY_PALETTE.teal];
  let hash = 0;
  for (let i = 0; i < n.length; i++) hash = (hash * 31 + n.charCodeAt(i)) >>> 0;
  return fallback[hash % fallback.length];
}

export interface ReplayFrame {
  stage: "submitted" | "select" | "retrieve" | "reflect" | "assemble" | "complete";
  label: string;
  detail: string;
  tone: "ours" | "ok" | "warn" | "danger" | "neutral";
  selectedCats: Set<string> | null;
  anchors: Map<string, number>;
  newestNodes: Set<string>;
  allScores: Map<string, number>;
  retrieved: Set<string>;
  skipped: Map<string, string>;
  expandedVia: Map<string, "neighbour" | "shared">;
  activeNodes: Set<string>;
  activeEdge: { from: string; to: string; kind: "expand" | "skip" | "shared" } | null;
  sharedTargets: Set<string>;
  dropped: Set<string>;
  injected: Set<string> | null;
  sufficiency: { step: number; sufficient: boolean; missing?: string } | null;
}

function findSourceForExpand(
  target: Node,
  retrieved: Set<string>,
  via: "neighbour" | "shared",
  byId: Map<string, Node>,
): string | null {
  if (via === "shared") {
    for (const id of retrieved) {
      const n = byId.get(id);
      if (!n) continue;
      if (n.shared_with.includes(target.node_id) || target.shared_with.includes(id)) return id;
    }
  }
  let best: Node | null = null;
  let bestDist = Infinity;
  for (const id of retrieved) {
    const n = byId.get(id);
    if (!n || n.category !== target.category) continue;
    const dist = Math.abs(n.version - target.version);
    if (dist < bestDist) {
      bestDist = dist;
      best = n;
    }
  }
  return best?.node_id ?? null;
}

/** Build authentic step-by-step replay frames strictly from recorded backend trace events. */
export function buildReplayFrames(
  trace: TraceEvent[],
  memory: MemoryView | null,
  queryText?: string,
  streaming?: boolean,
): ReplayFrame[] {
  const byId = new Map<string, Node>();
  if (memory) {
    for (const ch of Object.values(memory.chains)) {
      for (const n of ch) byId.set(n.node_id, n);
    }
  }

  const events = trace.filter((e) => e.type !== "response");
  if (!events.length && !streaming) return [];

  let selectedCats: Set<string> | null = null;
  const anchors = new Map<string, number>();
  const newestNodes = new Set<string>();
  const allScores = new Map<string, number>();
  const retrieved = new Set<string>();
  const skipped = new Map<string, string>();
  const expandedVia = new Map<string, "neighbour" | "shared">();
  let dropped = new Set<string>();
  let injected: Set<string> | null = null;
  let sufficiency: ReplayFrame["sufficiency"] = null;

  const snap = (
    stage: ReplayFrame["stage"],
    label: string,
    detail: string,
    tone: ReplayFrame["tone"],
    activeNodes: string[],
    activeEdge: ReplayFrame["activeEdge"] = null,
    sharedTargets: string[] = [],
  ): ReplayFrame => ({
    stage,
    label,
    detail,
    tone,
    selectedCats: selectedCats ? new Set(selectedCats) : null,
    anchors: new Map(anchors),
    newestNodes: new Set(newestNodes),
    allScores: new Map(allScores),
    retrieved: new Set(retrieved),
    skipped: new Map(skipped),
    expandedVia: new Map(expandedVia),
    activeNodes: new Set(activeNodes),
    activeEdge,
    sharedTargets: new Set(sharedTargets),
    dropped: new Set(dropped),
    injected: injected ? new Set(injected) : null,
    sufficiency,
  });

  const frames: ReplayFrame[] = [];
  if (queryText) {
    frames.push(snap("submitted", "Query submitted", `“${queryText}”`, "ours", []));
  }

  for (const e of events) {
    const d = e as unknown as TraceDetail;
    switch (e.type) {
      case "categories_selected": {
        const cats = d.categories ?? [];
        selectedCats = new Set(cats);
        const detail = cats.length
          ? `Selected ${cats.length} topic${cats.length > 1 ? "s" : ""}: ${cats.join(", ")}${d.mode ? ` (${d.mode})` : ""}`
          : d.note ?? "No topics needed — answering without memory";
        frames.push(snap("select", "Category selection (P_sel)", detail, cats.length ? "ours" : "neutral", []));
        break;
      }
      case "anchor": {
        const nid = String(d.node_id ?? "");
        const score = Number(d.score ?? 0);
        const rawScores = (e as Record<string, unknown>).scores as Record<string, number> | undefined;
        if (rawScores) {
          for (const [k, v] of Object.entries(rawScores)) allScores.set(k, Number(v));
        }
        const start = d.start ?? [];
        const activeIds: string[] = [];
        if (start.length) {
          for (const s of start) {
            retrieved.add(s.node_id);
            activeIds.push(s.node_id);
            if (s.reason === "newest") newestNodes.add(s.node_id);
            else anchors.set(s.node_id, Number(s.score ?? score));
          }
          const summary = start
            .map(
              (s) =>
                `v${s.node_id.split("#")[1]} (${s.reason === "newest" ? "newest" : `cos ${Number(s.score ?? 0).toFixed(3)}`})`,
            )
            .join(" + ");
          frames.push(
            snap(
              "retrieve",
              `Memory retrieval · ${d.category}`,
              `Starting context: ${summary}`,
              "ours",
              activeIds,
            ),
          );
        } else {
          if (nid) {
            anchors.set(nid, score);
            retrieved.add(nid);
          }
          frames.push(
            snap(
              "retrieve",
              `Anchor in ${d.category}: v${nid.split("#")[1] ?? "?"}`,
              `Top cosine similarity (${score.toFixed(3)}) — no LLM call`,
              "ours",
              nid ? [nid] : [],
            ),
          );
        }
        break;
      }
      case "sufficiency": {
        const ok = Boolean(d.sufficient);
        sufficiency = { step: Number(d.step ?? 1), sufficient: ok, missing: d.missing };
        frames.push(
          snap(
            "reflect",
            `Reflective check: ${ok ? "Sufficient" : "Need more context"} (P_suf · step ${sufficiency.step})`,
            ok ? "Retrieved context covers the query" : d.missing ? `Missing: ${d.missing}` : "Expanding neighbouring nodes",
            ok ? "ok" : "warn",
            [...retrieved],
          ),
        );
        break;
      }
      case "shared_jump": {
        const targets = d.targets ?? [];
        frames.push(
          snap(
            "reflect",
            "Cross-topic shared jump",
            targets.length
              ? `Following links to ${targets.map((t) => t.replace("#", " v")).join(", ")}`
              : "Following shared cross-topic links",
            "warn",
            targets,
            null,
            targets,
          ),
        );
        break;
      }
      case "expand": {
        const nid = String(d.node_id ?? "");
        const via = ((e as Record<string, unknown>).via === "shared" ? "shared" : "neighbour") as "neighbour" | "shared";
        const targetNode = byId.get(nid);
        const fromId = targetNode ? findSourceForExpand(targetNode, retrieved, via, byId) : null;
        if (d.added) {
          retrieved.add(nid);
          expandedVia.set(nid, via);
        } else {
          skipped.set(nid, d.reason ?? "not needed");
        }
        frames.push(
          snap(
            "reflect",
            `${d.added ? "Expanded" : "Skipped"} ${nid.replace("#", " v")} (P_nbr)`,
            d.reason || (d.added ? "Added helpful historical/newer context" : "Not needed for this query"),
            d.added ? "ok" : "neutral",
            nid ? [nid] : [],
            fromId && nid
              ? { from: fromId, to: nid, kind: d.added ? (via === "shared" ? "shared" : "expand") : "skip" }
              : null,
          ),
        );
        break;
      }
      case "dedupe": {
        const droppedList = ((e as Record<string, unknown>).dropped as string[] | undefined) ?? [];
        if (droppedList.length) dropped = new Set(droppedList);
        if (d.removed_sentences) {
          frames.push(
            snap(
              "assemble",
              `Context assembly · trimmed ${d.removed_sentences} duplicate${d.removed_sentences > 1 ? "s" : ""}`,
              droppedList.length
                ? `Dropped redundant: ${droppedList.map((x) => x.replace("#", " v")).join(", ")}`
                : "Deduplicated repeated sentences across versions",
              "neutral",
              droppedList,
            ),
          );
        }
        break;
      }
      case "memory_injected": {
        const nodes = d.nodes ?? [];
        injected = new Set(nodes);
        frames.push(
          snap(
            "complete",
            `Context ready · ${d.tokens ?? 0} tokens injected`,
            nodes.length ? `Final nodes: ${nodes.map((n) => n.replace("#", " v")).join(", ")}` : "0 tokens injected (no memory needed)",
            "ok",
            nodes,
          ),
        );
        break;
      }
      default:
        break;
    }
  }

  return frames;
}

export interface QueryRecord {
  userMsg: Message;
  chainMsg: Message | null;
  rsumMsg: Message | null;
}

/** Extract real user query turns and pair each with its actual Rsum & ChainRsum replies. */
export function buildQueryHistory(messages: Message[]): QueryRecord[] {
  const records: QueryRecord[] = [];
  const byUserId = new Map<number, QueryRecord>();

  for (const m of messages) {
    if (m.role === "user") {
      const rec: QueryRecord = { userMsg: m, chainMsg: null, rsumMsg: null };
      records.push(rec);
      byUserId.set(m.id, rec);
    } else if (m.engine !== "preset") {
      const rec = (m.reply_to != null && byUserId.get(m.reply_to)) || records[records.length - 1];
      if (!rec) continue;
      if (m.engine?.startsWith("chainrsum")) rec.chainMsg = m;
      else if (m.engine === "rsum") rec.rsumMsg = m;
    }
  }
  return records.filter((r) => r.chainMsg || r.rsumMsg || r.userMsg.id > 0);
}

export function formatTimestamp(s: string): string {
  if (!s) return "";
  const d = new Date(s.replace(" ", "T") + (s.endsWith("Z") ? "" : "Z"));
  if (Number.isNaN(d.getTime())) return s;
  return d.toLocaleString([], { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" });
}

