import type { Chat } from "./types";

/** Safe localStorage (may throw in private windows). */
export const store = {
  get<T>(key: string, fallback: T): T {
    try {
      const v = localStorage.getItem(key);
      return v === null ? fallback : (JSON.parse(v) as T);
    } catch {
      return fallback;
    }
  },
  set(key: string, value: unknown) {
    try {
      localStorage.setItem(key, JSON.stringify(value));
    } catch {
      /* ignore */
    }
  },
};

/** SQLite "YYYY-MM-DD HH:MM:SS" (UTC) -> Date. */
export function parseUtc(s: string): Date {
  return new Date(s.replace(" ", "T") + (s.endsWith("Z") ? "" : "Z"));
}

export function groupChats(chats: Chat[]): [string, Chat[]][] {
  const now = new Date();
  const startOfDay = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
  const day = 86_400_000;
  const groups: Record<string, Chat[]> = {};
  const order = ["Today", "Yesterday", "Previous 7 days", "Older"];
  for (const c of chats) {
    const t = parseUtc(c.updated_at).getTime();
    const g = t >= startOfDay ? "Today" : t >= startOfDay - day ? "Yesterday"
      : t >= startOfDay - 7 * day ? "Previous 7 days" : "Older";
    (groups[g] ??= []).push(c);
  }
  return order.filter((g) => groups[g]?.length).map((g) => [g, groups[g]]);
}

/** "Work#2" -> "Work v2" */
export function nodeLabel(id: string): string {
  const i = id.lastIndexOf("#");
  return i < 0 ? id : `${id.slice(0, i)} v${id.slice(i + 1)}`;
}

export const ENGINE_LABELS: Record<string, string> = {
  chainrsum: "ChainRsum",
  rsum: "Rsum (paper)",
  context_only: "Context only",
  bm25: "BM25",
  flat_rag: "Flat-RAG",
};

export function engineLabel(spec: string | null | undefined): string {
  if (!spec) return "";
  const [name, variant] = spec.split(":");
  const base = ENGINE_LABELS[name] ?? name;
  if (!variant) return base;
  if (variant.toUpperCase() === "V9-SPEC") return `${base} · spec original (top-1)`;
  if ((name === "bm25" || name === "flat_rag") && /^\d+$/.test(variant)) return `${base} (k=${variant})`;
  return `${base} · ${variant}`;
}

export function cx(...parts: (string | false | null | undefined)[]): string {
  return parts.filter(Boolean).join(" ");
}
