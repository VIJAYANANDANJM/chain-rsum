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
};

export function engineLabel(spec: string | null | undefined): string {
  if (!spec) return "";
  const [name, variant] = spec.split(":");
  const base = ENGINE_LABELS[name] ?? name;
  if (variant?.toUpperCase() === "V9-SPEC") return `${base} · spec original (top-1)`;
  if (variant?.toUpperCase() === "V9-FLAT") return `${base} · flat categories`;
  return variant ? `${base} · ${variant}` : base;
}

export const SEP = " › ";

/** Categories in tree order (each parent followed by its subtopics), with depth. */
export function treeOrder<T extends { name: string; parent: string | null }>(cats: T[]): (T & { depth: number })[] {
  const kids = new Map<string | null, T[]>();
  for (const c of cats) {
    const p = c.parent && cats.some((x) => x.name === c.parent) ? c.parent : null;
    kids.set(p, [...(kids.get(p) ?? []), c]);
  }
  const out: (T & { depth: number })[] = [];
  const walk = (parent: string | null, depth: number) => {
    for (const c of kids.get(parent) ?? []) {
      out.push({ ...c, depth });
      walk(c.name, depth + 1);
    }
  };
  walk(null, 0);
  return out;
}

export function cx(...parts: (string | false | null | undefined)[]): string {
  return parts.filter(Boolean).join(" ");
}
