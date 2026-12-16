import { ArrowRightLeft, Check, FlaskConical, ShieldCheck, X } from "lucide-react";
import { useEffect, useState } from "react";
import { api, ApiError } from "../lib/api";
import type { Chat, LabProfile } from "../lib/types";
import { cx, parseUtc } from "../lib/util";
import { Button, Spinner } from "./ui";

/** Modal to copy selected Live chats into a Lab sandbox (never alters Live chats or memory). */
export function ImportLiveModal({
  open,
  onClose,
  profiles,
  currentProfileId,
  importingStatus,
  onImport,
}: {
  open: boolean;
  onClose: () => void;
  profiles: LabProfile[];
  currentProfileId: string | null;
  importingStatus: string | null;
  onImport: (opts: { chatIds: number[]; profileId: string | null; name: string }) => void;
}) {
  const [liveChats, setLiveChats] = useState<Chat[]>([]);
  const [selected, setSelected] = useState<Set<number>>(new Set());
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [target, setTarget] = useState<"new" | "current">("new");
  const [sandboxName, setSandboxName] = useState("");

  useEffect(() => {
    if (!open) return;
    setError("");
    setLoading(true);
    setTarget("new");
    setSandboxName("");
    api<Chat[]>("/chats?mode=live")
      .then((rows) => {
        const nonEmpty = rows.filter((c) => c.message_count > 0);
        setLiveChats(nonEmpty);
        setSelected(new Set(nonEmpty.map((c) => c.id)));
      })
      .catch((e) => setError(e instanceof ApiError ? e.message : "Could not load Live chats."))
      .finally(() => setLoading(false));
  }, [open]);

  if (!open) return null;

  const currentProfile = profiles.find((p) => p.id === currentProfileId) ?? null;

  function toggle(id: number) {
    setSelected((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  }

  function submit(e: React.FormEvent) {
    e.preventDefault();
    if (!selected.size || importingStatus) return;
    onImport({
      chatIds: liveChats.filter((c) => selected.has(c.id)).map((c) => c.id),
      profileId: target === "current" && currentProfile ? currentProfile.id : null,
      name: sandboxName.trim(),
    });
  }

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/45 p-4 backdrop-blur-[3px]"
      onClick={(e) => {
        if (e.target === e.currentTarget && !importingStatus) onClose();
      }}
    >
      <form
        onSubmit={submit}
        className="animate-modal w-full max-w-md rounded-2xl border border-line bg-elevated p-5 shadow-[var(--shadow-lg)]"
        role="dialog"
        aria-modal="true"
        aria-labelledby="import-live-title"
      >
        <div className="flex items-start justify-between gap-3">
          <div>
            <h2 id="import-live-title" className="flex items-center gap-2 text-[16px] font-semibold text-fg">
              <ArrowRightLeft className="size-4 text-accent" /> Export Live chats to sandbox
            </h2>
            <p className="mt-1.5 text-[12.5px] leading-relaxed text-muted">
              Copies selected Live chats into an isolated Lab sandbox and builds memories in both{" "}
              <strong className="text-fg">Rsum</strong> and <strong className="text-fg">ChainRsum</strong>.
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            disabled={!!importingStatus}
            aria-label="Close"
            className="rounded-lg p-1 text-muted hover:bg-panel-2 hover:text-fg disabled:opacity-40 cursor-pointer"
          >
            <X className="size-4" />
          </button>
        </div>

        <div className="mt-3 flex items-center gap-2 rounded-xl border border-ok/20 bg-ok-soft px-3 py-2 text-[11.5px] text-ok">
          <ShieldCheck className="size-3.5 shrink-0" />
          <span>Read-only copy — your Live chats and Live memory remain untouched.</span>
        </div>

        <div className="mt-4">
          {loading ? (
            <div className="flex items-center justify-center gap-2 py-8 text-[13px] text-muted">
              <Spinner className="size-4" /> Loading Live chats…
            </div>
          ) : error ? (
            <p className="rounded-xl border border-danger/25 bg-danger-soft p-3 text-[12.5px] text-danger">{error}</p>
          ) : !liveChats.length ? (
            <p className="rounded-xl border border-dashed border-line bg-panel/60 p-5 text-center text-[13px] text-muted">
              No non-empty Live chats yet. Have a chat in Live mode first, then export it here to compare.
            </p>
          ) : (
            <>
              <div className="mb-2 flex items-center justify-between text-[12px] text-muted">
                <span>
                  Live chats (<span className="font-mono font-medium text-fg">{selected.size}/{liveChats.length}</span>)
                </span>
                <div className="flex gap-2.5 text-[11.5px]">
                  <button
                    type="button"
                    onClick={() => setSelected(new Set(liveChats.map((c) => c.id)))}
                    className="hover:text-fg cursor-pointer"
                  >
                    Select all
                  </button>
                  <button type="button" onClick={() => setSelected(new Set())} className="hover:text-fg cursor-pointer">
                    Clear
                  </button>
                </div>
              </div>
              <ul className="max-h-48 space-y-1.5 overflow-y-auto scroll-thin rounded-xl border border-line bg-panel p-2">
                {liveChats.map((c) => {
                  const checked = selected.has(c.id);
                  const d = parseUtc(c.updated_at);
                  const date = Number.isNaN(d.getTime())
                    ? ""
                    : d.toLocaleDateString([], { month: "short", day: "numeric" });
                  return (
                    <li key={c.id}>
                      <button
                        type="button"
                        onClick={() => toggle(c.id)}
                        className={cx(
                          "flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-left text-[12.5px] transition-all cursor-pointer",
                          checked
                            ? "bg-elevated text-fg shadow-[var(--shadow-xs)]"
                            : "text-muted hover:bg-panel-2/75",
                        )}
                      >
                        <span
                          className={cx(
                            "flex size-4 shrink-0 items-center justify-center rounded border transition-colors",
                            checked ? "border-accent bg-accent text-accent-fg" : "border-line-strong bg-bg",
                          )}
                        >
                          {checked && <Check className="size-3" />}
                        </span>
                        <span className="min-w-0 flex-1 truncate font-medium">{c.title}</span>
                        <span className="shrink-0 font-mono text-[10.5px] text-muted">
                          {c.message_count}m{date ? ` · ${date}` : ""}
                        </span>
                      </button>
                    </li>
                  );
                })}
              </ul>

              <div className="mt-4 space-y-2">
                <div className="text-[12px] font-medium text-muted">Target Lab sandbox</div>
                <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                  <button
                    type="button"
                    onClick={() => setTarget("new")}
                    className={cx(
                      "flex items-center gap-2 rounded-xl border px-3 py-2 text-left text-[12.5px] transition-all cursor-pointer",
                      target === "new"
                        ? "border-accent bg-accent-soft text-fg shadow-[var(--shadow-xs)]"
                        : "border-line bg-bg text-muted hover:text-fg",
                    )}
                  >
                    <FlaskConical className="size-3.5 shrink-0 text-accent" />
                    <span className="truncate font-medium">New sandbox</span>
                  </button>
                  <button
                    type="button"
                    disabled={!currentProfile}
                    onClick={() => setTarget("current")}
                    className={cx(
                      "flex items-center gap-2 rounded-xl border px-3 py-2 text-left text-[12.5px] transition-all disabled:opacity-40 cursor-pointer",
                      target === "current"
                        ? "border-accent bg-accent-soft text-fg shadow-[var(--shadow-xs)]"
                        : "border-line bg-bg text-muted hover:text-fg",
                    )}
                  >
                    <FlaskConical className="size-3.5 shrink-0" />
                    <span className="truncate font-medium">
                      {currentProfile ? currentProfile.name : "No active sandbox"}
                    </span>
                  </button>
                </div>
                {target === "new" && (
                  <input
                    value={sandboxName}
                    onChange={(e) => setSandboxName(e.target.value)}
                    placeholder={`Live import (${selected.size} chat${selected.size === 1 ? "" : "s"})`}
                    maxLength={60}
                    className="h-9 w-full rounded-xl border border-line bg-bg px-3 text-[12.5px] text-fg placeholder:text-muted-soft focus:border-accent focus:outline-none"
                  />
                )}
              </div>
            </>
          )}
        </div>

        {importingStatus && (
          <div className="mt-3.5 flex items-center gap-2 rounded-xl border border-line bg-panel px-3 py-2 text-[12px] text-muted">
            <Spinner className="size-3.5" />
            <span>{importingStatus}</span>
          </div>
        )}

        <div className="mt-5 flex items-center justify-end gap-2">
          <Button type="button" size="sm" variant="ghost" onClick={onClose} disabled={!!importingStatus}>
            Cancel
          </Button>
          <Button
            type="submit"
            size="sm"
            variant="primary"
            loading={!!importingStatus}
            disabled={!selected.size || loading}
          >
            Export to sandbox & test
          </Button>
        </div>
      </form>
    </div>
  );
}
