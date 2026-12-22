import {
  ArrowLeft, ArrowRightLeft, ChevronDown, Download, GitFork, History, List, Search, Trash2,
} from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { api, ApiError } from "../lib/api";
import type { Chat, MemoryView, Node } from "../lib/types";
import { cx, parseUtc } from "../lib/util";
import { ChainGraph } from "./ChainGraph";
import { NodeInspectorPanel, type InspectedNode } from "./NodeInspectorPanel";
import { Badge, Button, Spinner } from "./ui";

function when(s: string): string {
  if (!s) return "";
  const d = parseUtc(s);
  const days = Math.floor((Date.now() - d.getTime()) / 86_400_000);
  const time = d.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
  if (days < 1 && d.getDate() === new Date().getDate()) return `today, ${time}`;
  if (days < 2) return `yesterday, ${time}`;
  return d.toLocaleDateString([], { day: "numeric", month: "short", year: "numeric" });
}

function chatIdOf(sessionId: string | number): number | null {
  const m = /^c(\d+)\./.exec(String(sessionId));
  return m ? Number(m[1]) : null;
}

/** Live "My memory" page: 2.5D spatial knowledge graph & versioned topic cards. */
export function MyMemory({
  chats,
  refreshKey,
  onBack,
  onOpenChat,
  onTestInLab,
  toast,
}: {
  chats: Chat[];
  refreshKey: number;
  onBack: () => void;
  onOpenChat: (id: number) => void;
  onTestInLab?: () => void;
  toast: (text: string, tone?: "ok" | "danger" | "neutral") => void;
}) {
  const [memory, setMemory] = useState<MemoryView | null>(null);
  const [error, setError] = useState("");
  const [filter, setFilter] = useState("");
  const [deleting, setDeleting] = useState(false);
  const [exporting, setExporting] = useState(false);
  const [layout, setLayout] = useState<"tree" | "list">("tree");
  const [selectedNode, setSelectedNode] = useState<InspectedNode | null>(null);

  useEffect(() => {
    api<MemoryView>("/memory")
      .then(setMemory)
      .catch((e) => setError(e instanceof ApiError ? e.message : "Could not load your memory."));
  }, [refreshKey]);

  const chatTitle = useMemo(() => new Map(chats.map((c) => [c.id, c.title])), [chats]);
  const catMetaMap = useMemo(
    () => new Map((memory?.categories ?? []).map((c) => [c.name, c])),
    [memory],
  );
  const topics = useMemo(() => {
    if (!memory) return [];
    const q = filter.trim().toLowerCase();
    return Object.entries(memory.chains)
      .filter(([, chain]) => chain.length)
      .map(([name, chain]) => ({
        name,
        chain,
        latest: chain[chain.length - 1],
        meta: catMetaMap.get(name),
        depth: name.split(" › ").length,
      }))
      .filter(
        (t) => !q || t.name.toLowerCase().includes(q) || t.chain.some((n) => n.text.toLowerCase().includes(q)),
      )
      .sort((a, b) => a.name.localeCompare(b.name));
  }, [memory, filter, catMetaMap]);

  const unsaved = chats.filter((c) => c.unwritten > 0 && c.write_status !== "writing" && c.write_status !== "queued");
  const saving = chats.some((c) => c.write_status === "writing" || c.write_status === "queued");

  async function exportData() {
    setExporting(true);
    try {
      const data = await api<unknown>("/export");
      const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }));
      const a = Object.assign(document.createElement("a"), {
        href: url,
        download: `chainrsum-export-${new Date().toISOString().slice(0, 10)}.json`,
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
    if (
      !confirm(
        "Delete everything ChainRsum remembers about you?\n\nYour chats stay, but they won't be re-learned. This cannot be undone.",
      )
    ) {
      return;
    }
    setDeleting(true);
    try {
      await api("/memory", { method: "DELETE" });
      setMemory(await api<MemoryView>("/memory"));
      setSelectedNode(null);
      toast("Your memory was deleted.", "ok");
    } catch {
      toast("Could not delete memory.", "danger");
    } finally {
      setDeleting(false);
    }
  }

  const versions = topics.reduce((n, t) => n + t.chain.length, 0);
  const selectedChainId = selectedNode?.engine === "chainrsum" ? selectedNode.node.node_id : null;

  return (
    <div className="animate-enter mx-auto w-full max-w-5xl px-4 py-7 sm:px-6">
      <button
        onClick={onBack}
        className="mb-5 inline-flex items-center gap-1.5 text-[12.5px] font-medium text-muted transition-colors hover:text-fg cursor-pointer"
      >
        <ArrowLeft className="size-3.5" /> Back to chat
      </button>

      <div className="flex flex-wrap items-start justify-between gap-4">
        <div className="min-w-0 flex-1">
          <h1 className="font-serif text-[34px] leading-[1.1] tracking-[-0.02em] text-fg">My memory</h1>
          <p className="mt-2 max-w-xl text-[13.5px] leading-relaxed text-muted">
            What ChainRsum has learned across your chats. Whenever facts evolve, older versions remain preserved as
            history.
          </p>
        </div>

        <div className="flex flex-wrap gap-2">
          {onTestInLab && (
            <Button
              size="sm"
              variant="secondary"
              onClick={onTestInLab}
              title="Copy Live chats to an isolated Lab sandbox without affecting Live"
            >
              <ArrowRightLeft className="size-3.5 text-accent" /> Test in Lab
            </Button>
          )}
          <Button size="sm" variant="secondary" onClick={exportData} loading={exporting}>
            <Download className="size-3.5" /> Export JSON
          </Button>
          <Button size="sm" variant="danger" onClick={deleteAll} loading={deleting} disabled={!memory?.node_count}>
            <Trash2 className="size-3.5" /> Delete memory
          </Button>
        </div>
      </div>

      {(saving || unsaved.length > 0) && (
        <div className="mt-5 flex items-center gap-2.5 rounded-xl border border-line bg-elevated px-3.5 py-2.5 text-[12.5px] text-muted shadow-[var(--shadow-xs)]">
          {saving ? (
            <>
              <Spinner className="size-3.5" /> Saving recent chats to memory…
            </>
          ) : (
            <>
              {unsaved.length} chat{unsaved.length > 1 ? "s have" : " has"} unwritten messages. They save automatically
              when you switch chats or after 30 minutes idle.
            </>
          )}
        </div>
      )}

      {error && <p className="mt-6 text-[13px] text-danger">{error}</p>}
      {!memory && !error && (
        <div className="mt-10 flex justify-center">
          <Spinner />
        </div>
      )}

      {memory && (
        <>
          <div className="mt-6 flex flex-wrap items-center gap-3">
            <div className="flex flex-1 items-center gap-2 text-[13px] text-muted">
              <span className="font-mono font-medium text-fg">{topics.length}</span> topic
              {topics.length === 1 ? "" : "s"}
              <span className="text-muted-soft">·</span>
              <span className="font-mono font-medium text-fg">{versions}</span> saved version
              {versions === 1 ? "" : "s"}
            </div>

            <div className="inline-flex rounded-xl border border-line bg-panel p-0.5 text-[12px]">
              <button
                type="button"
                onClick={() => setLayout("tree")}
                className={cx(
                  "inline-flex items-center gap-1.5 rounded-[9px] px-2.5 py-1 font-medium transition-all cursor-pointer",
                  layout === "tree" ? "bg-elevated text-fg shadow-[var(--shadow-xs)]" : "text-muted hover:text-fg",
                )}
              >
                <GitFork className="size-3.5" /> Graph
              </button>
              <button
                type="button"
                onClick={() => setLayout("list")}
                className={cx(
                  "inline-flex items-center gap-1.5 rounded-[9px] px-2.5 py-1 font-medium transition-all cursor-pointer",
                  layout === "list" ? "bg-elevated text-fg shadow-[var(--shadow-xs)]" : "text-muted hover:text-fg",
                )}
              >
                <List className="size-3.5" /> List
              </button>
            </div>

            <div className="flex w-56 items-center gap-2 rounded-xl border border-line bg-elevated px-2.5 shadow-[var(--shadow-xs)] focus-within:border-accent">
              <Search className="size-3.5 text-muted" />
              <input
                value={filter}
                onChange={(e) => setFilter(e.target.value)}
                placeholder="Search memory…"
                aria-label="Search memory"
                className="h-8 w-full bg-transparent text-[12.5px] text-fg placeholder:text-muted-soft focus:outline-none"
              />
            </div>
          </div>

          {memory.node_count === 0 ? (
            <div className="mt-8 rounded-2xl border border-dashed border-line bg-elevated/60 px-6 py-12 text-center">
              <p className="font-medium text-fg">Nothing saved yet</p>
              <p className="mx-auto mt-1.5 max-w-md text-[13px] leading-relaxed text-muted">
                Chat normally in Live mode. When you switch chats, or click Save to memory, durable facts are organized
                into versioned topics here.
              </p>
            </div>
          ) : layout === "tree" ? (
            <div className="mt-4 space-y-3">
              <ChainGraph
                memory={memory}
                activeFrame={null}
                rootLabel="My Memory"
                selectedNodeId={selectedChainId}
                onSelectNode={(sel) => setSelectedNode(sel)}
                externalSearch={filter}
                fitKey={`mymem-${memory.node_count}`}
                className="h-[520px]"
              />
              {selectedNode && (
                <NodeInspectorPanel
                  selected={selectedNode}
                  memory={memory}
                  activeFrame={null}
                  onSelectChainNode={(node) => setSelectedNode({ engine: "chainrsum", node })}
                  onOpenChat={onOpenChat}
                  onClose={() => setSelectedNode(null)}
                />
              )}
            </div>
          ) : (
            <div className="mt-4 space-y-3">
              {topics.map((t) => (
                <TopicCard
                  key={t.name}
                  name={t.name}
                  depth={t.depth}
                  status={t.meta?.status}
                  mergedInto={t.meta?.merged_into}
                  chain={t.chain}
                  chatTitle={chatTitle}
                  onOpenChat={onOpenChat}
                />
              ))}
              {!topics.length && <p className="text-[13px] text-muted">No memory matches “{filter}”.</p>}
            </div>
          )}
        </>
      )}
    </div>
  );
}

function Source({
  node,
  chatTitle,
  onOpenChat,
}: {
  node: Node;
  chatTitle: Map<number, string>;
  onOpenChat: (id: number) => void;
}) {
  const id = chatIdOf(node.session_id);
  const title = id != null ? chatTitle.get(id) : undefined;
  return (
    <span className="text-[11.5px] text-muted">
      Saved {when(node.created_at)}
      {id != null &&
        (title ? (
          <>
            {" "}
            · from{" "}
            <button onClick={() => onOpenChat(id)} className="font-medium text-accent hover:underline cursor-pointer">
              “{title}”
            </button>
          </>
        ) : (
          <> · from a deleted chat</>
        ))}
    </span>
  );
}

function TopicCard({
  name,
  depth = 1,
  status,
  mergedInto,
  chain,
  chatTitle,
  onOpenChat,
}: {
  name: string;
  depth?: number;
  status?: string;
  mergedInto?: string | null;
  chain: Node[];
  chatTitle: Map<number, string>;
  onOpenChat: (id: number) => void;
}) {
  const [open, setOpen] = useState(false);
  const latest = chain[chain.length - 1];
  const older = chain.slice(0, -1).reverse();

  return (
    <section
      style={depth > 1 ? { marginLeft: `${(depth - 1) * 20}px` } : undefined}
      className={cx(
        "rounded-2xl border border-line bg-elevated p-4.5 shadow-[var(--shadow-sm)] transition-colors hover:border-line-strong",
        status === "split" && "opacity-80",
      )}
    >
      <div className="mb-2 flex flex-wrap items-center gap-x-2.5 gap-y-1">
        <h2 className="text-[15px] font-semibold text-fg">{name}</h2>
        <Badge tone="accent" className="font-mono">
          v{latest.version}
        </Badge>
        {status === "split" && <Badge tone="neutral">split (history)</Badge>}
        {status === "merged" && (
          <Badge tone="neutral">merged{mergedInto ? ` → ${mergedInto}` : ""}</Badge>
        )}
        <Source node={latest} chatTitle={chatTitle} onOpenChat={onOpenChat} />
      </div>
      <p className="text-[13.5px] leading-relaxed text-fg">{latest.text}</p>
      {older.length > 0 && (
        <>
          <button
            onClick={() => setOpen(!open)}
            className="mt-3 inline-flex items-center gap-1.5 text-[12.5px] font-medium text-muted transition-colors hover:text-fg cursor-pointer"
          >
            <History className="size-3.5" />
            {open ? "Hide" : "Show"} {older.length} earlier version{older.length > 1 ? "s" : ""}
            <ChevronDown className={cx("size-3.5 transition-transform duration-150", open && "rotate-180")} />
          </button>
          {open && (
            <ol className="animate-enter mt-3 space-y-2.5 border-l border-line pl-4">
              {older.map((n) => (
                <li key={n.node_id}>
                  <div className="flex items-center gap-2">
                    <span className="font-mono text-[11px] font-semibold text-muted">v{n.version}</span>
                    <Source node={n} chatTitle={chatTitle} onOpenChat={onOpenChat} />
                  </div>
                  <p className="mt-0.5 text-[13px] leading-relaxed text-muted">{n.text}</p>
                </li>
              ))}
            </ol>
          )}
        </>
      )}
    </section>
  );
}
