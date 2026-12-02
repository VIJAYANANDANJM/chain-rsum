import { ArrowLeft, ChevronDown, Download, History, Search, Trash2 } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { api, ApiError } from "../lib/api";
import type { Chat, MemoryView, Node } from "../lib/types";
import { cx, parseUtc, SEP, treeOrder } from "../lib/util";
import { Button, Spinner } from "./ui";

function when(s: string): string {
  if (!s) return "";
  const d = parseUtc(s);
  const days = Math.floor((Date.now() - d.getTime()) / 86_400_000);
  const time = d.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
  if (days < 1 && d.getDate() === new Date().getDate()) return `today, ${time}`;
  if (days < 2) return `yesterday, ${time}`;
  return d.toLocaleDateString([], { day: "numeric", month: "short", year: "numeric" });
}

/** "c12.s2" -> chat 12 */
function chatIdOf(sessionId: string | number): number | null {
  const m = /^c(\d+)\./.exec(String(sessionId));
  return m ? Number(m[1]) : null;
}

/** Live "My memory" page: what ChainRsum has learned, with version history per topic. */
export function MyMemory({ chats, refreshKey, onBack, onOpenChat, toast }: {
  chats: Chat[];
  refreshKey: number;
  onBack: () => void;
  onOpenChat: (id: number) => void;
  toast: (text: string, tone?: "ok" | "danger" | "neutral") => void;
}) {
  const [memory, setMemory] = useState<MemoryView | null>(null);
  const [error, setError] = useState("");
  const [filter, setFilter] = useState("");
  const [deleting, setDeleting] = useState(false);
  const [exporting, setExporting] = useState(false);

  useEffect(() => {
    api<MemoryView>("/memory").then(setMemory).catch((e) =>
      setError(e instanceof ApiError ? e.message : "Could not load your memory."));
  }, [refreshKey]);

  const chatTitle = useMemo(() => new Map(chats.map((c) => [c.id, c.title])), [chats]);
  const topics = useMemo(() => {
    if (!memory) return [];
    const q = filter.trim().toLowerCase();
    // Tree order (topic, then its subtopics); topics with the most recent update first.
    const cats = treeOrder(memory.categories).filter((c) => memory.chains[c.name]?.length && c.status !== "merged");
    const root = (n: string) => n.split(SEP)[0];
    const recent = new Map<string, string>();
    for (const c of cats) {
      const ch = memory.chains[c.name];
      const t = ch[ch.length - 1].created_at || "";
      if (t > (recent.get(root(c.name)) ?? "")) recent.set(root(c.name), t);
    }
    const order = new Map(cats.map((c, i) => [c.name, i]));
    return cats
      .map((c) => ({
        name: c.name, depth: c.depth, split: c.status === "split", chain: memory.chains[c.name],
        subtopics: memory.categories.filter((k) => k.parent === c.name && k.status !== "merged")
          .map((k) => k.name.split(SEP).slice(-1)[0]),
      }))
      .filter((t) => !q || t.name.toLowerCase().includes(q) || t.chain.some((n) => n.text.toLowerCase().includes(q)))
      .sort((a, b) => (recent.get(root(b.name)) ?? "").localeCompare(recent.get(root(a.name)) ?? "")
        || (order.get(a.name)! - order.get(b.name)!));
  }, [memory, filter]);

  const unsaved = chats.filter((c) => c.unwritten > 0 && c.write_status !== "writing" && c.write_status !== "queued");
  const saving = chats.some((c) => c.write_status === "writing" || c.write_status === "queued");

  async function exportData() {
    setExporting(true);
    try {
      const data = await api<unknown>("/export");
      const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }));
      const a = Object.assign(document.createElement("a"), {
        href: url, download: `chainrsum-export-${new Date().toISOString().slice(0, 10)}.json`,
      });
      a.click();
      URL.revokeObjectURL(url);
    } catch {
      toast("Export failed.", "danger");
    } finally {
      setExporting(false);
    }
  }

  async function deleteAll() {
    if (!confirm("Delete everything ChainRsum remembers about you?\n\nYour chats stay, but they won't be re-learned. This cannot be undone."))
      return;
    setDeleting(true);
    try {
      await api("/memory", { method: "DELETE" });
      setMemory(await api<MemoryView>("/memory"));
      toast("Your memory was deleted.", "ok");
    } catch {
      toast("Could not delete memory.", "danger");
    } finally {
      setDeleting(false);
    }
  }

  const versions = topics.reduce((n, t) => n + t.chain.length, 0);
  return (
    <div className="mx-auto w-full max-w-3xl px-4 py-6">
      <button onClick={onBack} className="mb-4 inline-flex items-center gap-1.5 text-[13px] text-muted hover:text-fg cursor-pointer">
        <ArrowLeft className="size-4" /> Back to chat
      </button>
      <div className="flex flex-wrap items-start gap-3">
        <div className="min-w-0 flex-1">
          <h1 className="text-xl font-semibold">My memory</h1>
          <p className="mt-1 text-[14px] text-muted">
            What ChainRsum has learned from your chats. When something changes, the older version is kept as history.
          </p>
        </div>
        <div className="flex gap-2">
          <Button size="sm" onClick={exportData} loading={exporting}><Download className="size-4" /> Export my data</Button>
          <Button size="sm" variant="danger" onClick={deleteAll} loading={deleting} disabled={!memory?.node_count}>
            <Trash2 className="size-4" /> Delete my memory
          </Button>
        </div>
      </div>

      {(saving || unsaved.length > 0) && (
        <div className="mt-4 flex items-center gap-2 rounded-lg border border-line bg-panel px-3 py-2 text-[13px] text-muted">
          {saving ? <><Spinner className="size-3.5" /> Saving recent chats to memory…</>
            : <>{unsaved.length} chat{unsaved.length > 1 ? "s have" : " has"} new messages not saved yet. They are saved when you
              switch chats or after 30 minutes idle.</>}
        </div>
      )}

      {error && <p className="mt-6 text-[13px] text-danger">{error}</p>}
      {!memory && !error && <div className="mt-10 flex justify-center"><Spinner /></div>}

      {memory && (
        <>
          <div className="mt-6 flex items-center gap-3">
            <p className="flex-1 text-[13px] text-muted">
              {topics.length} topic{topics.length === 1 ? "" : "s"} · {versions} saved version{versions === 1 ? "" : "s"}
            </p>
            <div className="flex w-56 items-center gap-2 rounded-lg border border-line px-2 focus-within:border-muted">
              <Search className="size-3.5 text-muted" />
              <input value={filter} onChange={(e) => setFilter(e.target.value)} placeholder="Search memory"
                aria-label="Search memory" className="h-8 w-full bg-transparent text-[13px] focus:outline-none" />
            </div>
          </div>
          {memory.node_count === 0 ? (
            <div className="mt-10 rounded-xl border border-dashed border-line px-6 py-10 text-center">
              <p className="font-medium">Nothing saved yet</p>
              <p className="mx-auto mt-1 max-w-md text-[13px] text-muted">
                Chat normally. When you switch to another chat, or after 30 minutes, useful facts — like your work, diet
                or plans — are saved here.
              </p>
            </div>
          ) : (
            <div className="mt-3 space-y-3">
              {topics.map((t) => (
                <TopicCard key={t.name} name={t.name} chain={t.chain} depth={t.depth} split={t.split}
                  subtopics={t.subtopics} chatTitle={chatTitle} onOpenChat={onOpenChat} />
              ))}
              {!topics.length && <p className="text-[13px] text-muted">No memory matches “{filter}”.</p>}
            </div>
          )}
        </>
      )}
    </div>
  );
}

function Source({ node, chatTitle, onOpenChat }:
  { node: Node; chatTitle: Map<number, string>; onOpenChat: (id: number) => void }) {
  const id = chatIdOf(node.session_id);
  const title = id != null ? chatTitle.get(id) : undefined;
  return (
    <span className="text-[12px] text-muted">
      Saved {when(node.created_at)}
      {id != null && (title ? (
        <> · from <button onClick={() => onOpenChat(id)} className="text-accent hover:underline cursor-pointer">“{title}”</button></>
      ) : <> · from a deleted chat</>)}
    </span>
  );
}

function TopicCard({ name, chain, depth, split, subtopics, chatTitle, onOpenChat }: {
  name: string; chain: Node[]; depth: number; split: boolean; subtopics: string[];
  chatTitle: Map<number, string>; onOpenChat: (id: number) => void;
}) {
  const parts = name.split(SEP);
  const [open, setOpen] = useState(false);
  const latest = chain[chain.length - 1];
  const older = chain.slice(0, -1).reverse();
  return (
    <section className={cx("rounded-xl border border-line p-4", split && "bg-panel")}
      style={{ marginLeft: depth * 20 }}>
      <div className="mb-1.5 flex flex-wrap items-center gap-x-3 gap-y-1">
        <h2 className="text-[15px] font-medium">
          {parts.length > 1 && <span className="font-normal text-muted">{parts.slice(0, -1).join(SEP)}{SEP}</span>}
          {parts[parts.length - 1]}
        </h2>
        <Source node={latest} chatTitle={chatTitle} onOpenChat={onOpenChat} />
      </div>
      {split && (
        <p className="mb-1.5 text-[12.5px] text-muted">
          This topic grew, so it is now kept as separate subtopics: <b>{subtopics.join(", ")}</b>. Below is how it
          looked before the split.
        </p>
      )}
      <p className={cx("text-[14px] leading-relaxed", split && "text-muted")}>{latest.text}</p>
      {older.length > 0 && (
        <>
          <button onClick={() => setOpen(!open)}
            className="mt-3 inline-flex items-center gap-1.5 text-[13px] text-muted hover:text-fg cursor-pointer">
            <History className="size-3.5" />
            {open ? "Hide" : "Show"} {older.length} earlier version{older.length > 1 ? "s" : ""}
            <ChevronDown className={cx("size-3.5 transition-transform", open && "rotate-180")} />
          </button>
          {open && (
            <ol className="mt-2 space-y-2 border-l border-line pl-4">
              {older.map((n) => (
                <li key={n.node_id}>
                  <Source node={n} chatTitle={chatTitle} onOpenChat={onOpenChat} />
                  <p className="text-[13px] leading-relaxed text-muted">{n.text}</p>
                </li>
              ))}
            </ol>
          )}
        </>
      )}
    </section>
  );
}
