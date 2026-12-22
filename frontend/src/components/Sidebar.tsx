import {
  ArrowRightLeft, BarChart3, Brain, Check, FlaskConical, LogOut, MessageSquare, Moon, MoreHorizontal,
  PanelLeftClose, Pencil, Plus, Search, Sparkles, Sun, Trash2, X,
} from "lucide-react";
import { useEffect, useRef, useState } from "react";
import type { Chat, LabProfile, Mode, Preset, User } from "../lib/types";
import { cx, groupChats } from "../lib/util";
import { Button, IconButton, LogoMark, Spinner } from "./ui";

export interface SidebarProps {
  user: User;
  mode: Mode;
  setMode: (m: Mode) => void;
  chats: Chat[];
  activeId: number | null;
  onSelect: (id: number) => void;
  onNew: () => void;
  q: string;
  setQ: (q: string) => void;
  onRename: (id: number, title: string) => void;
  onDelete: (id: number) => void;
  onLogout: () => void;
  theme: "light" | "dark";
  toggleTheme: () => void;
  profiles: LabProfile[];
  profileId: string | null;
  setProfileId: (id: string) => void;
  onNewProfile: () => void;
  presets: Preset[];
  onLoadPreset: (id: string) => void;
  presetStatus: string | null;
  onOpenImportLive: () => void;
  evalActive?: boolean;
  onOpenEval?: () => void;
  memoryActive: boolean;
  onOpenMemory: () => void;
  mobileOpen?: boolean;
  onCloseMobile?: () => void;
  collapsed?: boolean;
  onToggleCollapse?: () => void;
}

export function Sidebar(p: SidebarProps) {
  return (
    <>
      {/* Mobile backdrop */}
      {p.mobileOpen && (
        <div
          className="fixed inset-0 z-30 bg-black/35 backdrop-blur-[2px] md:hidden"
          onClick={p.onCloseMobile}
          aria-hidden="true"
        />
      )}
      <nav
        aria-label="Chats"
        className={cx(
          "fixed inset-y-0 left-0 z-40 flex h-full shrink-0 flex-col border-r border-line bg-panel transition-all duration-200 ease-out md:static md:translate-x-0",
          p.collapsed ? "md:w-0 md:overflow-hidden md:border-r-0 md:opacity-0" : "w-[272px]",
          p.mobileOpen ? "w-[272px] translate-x-0 shadow-[var(--shadow-lg)]" : "-translate-x-full",
        )}
      >
        <div className="p-3.5 pb-2.5">
          <div className="mb-3.5 flex items-center justify-between px-1">
            <div className="flex items-center gap-2">
              <LogoMark className="size-5 text-fg" />
              <span className="font-serif text-[21px] leading-none tracking-[-0.015em] text-fg">
                ChainRsum
              </span>
            </div>
            <div className="flex items-center gap-1">
              {p.onToggleCollapse && (
                <IconButton label="Collapse sidebar" onClick={p.onToggleCollapse} className="hidden size-7 md:inline-flex">
                  <PanelLeftClose className="size-4" />
                </IconButton>
              )}
              {p.onCloseMobile && (
                <IconButton label="Close menu" onClick={p.onCloseMobile} className="size-7 md:hidden">
                  <X className="size-4" />
                </IconButton>
              )}
            </div>
          </div>

          {/* Mode segmented switcher */}
          <div role="tablist" aria-label="Mode" className="mb-3 grid grid-cols-2 rounded-xl border border-line/80 bg-panel-2/70 p-0.5">
            {(
              [
                ["live", "Live"],
                ["lab", "Lab"],
              ] as const
            ).map(([m, label]) => (
              <button
                key={m}
                role="tab"
                aria-selected={p.mode === m}
                onClick={() => p.setMode(m)}
                className={cx(
                  "h-7.5 rounded-[9px] text-[12.5px] font-medium transition-all duration-150 cursor-pointer",
                  p.mode === m
                    ? "bg-elevated text-fg shadow-[var(--shadow-xs)]"
                    : "text-muted hover:text-fg",
                )}
              >
                {label}
              </button>
            ))}
          </div>

          {p.mode === "lab" && <LabSection {...p} />}

          <Button
            variant="secondary"
            className="h-9 w-full justify-start rounded-xl px-3 text-[13px] font-medium"
            onClick={() => {
              p.onNew();
              p.onCloseMobile?.();
            }}
          >
            <Plus className="size-4 text-accent" /> New chat
          </Button>

          <div className="mt-2 flex items-center gap-2 rounded-xl border border-transparent bg-bg/60 px-2.5 text-muted transition-all focus-within:border-line-strong focus-within:bg-elevated focus-within:shadow-[var(--shadow-xs)]">
            <Search className="size-3.5 shrink-0" />
            <input
              value={p.q}
              onChange={(e) => p.setQ(e.target.value)}
              placeholder="Search chats…"
              aria-label="Search chats"
              className="h-8 w-full bg-transparent text-[12.5px] text-fg placeholder:text-muted-soft focus:outline-none"
            />
            {p.q && (
              <button
                type="button"
                onClick={() => p.setQ("")}
                aria-label="Clear search"
                className="text-muted hover:text-fg cursor-pointer"
              >
                <X className="size-3" />
              </button>
            )}
          </div>
        </div>

        {/* Chat history list */}
        <div className="flex-1 overflow-y-auto scroll-thin px-2.5 pb-2">
          {p.chats.length === 0 && (
            <div className="mx-1 mt-3 rounded-xl border border-dashed border-line px-3 py-5 text-center text-[12px] leading-relaxed text-muted">
              {p.q
                ? "No chats match your search."
                : p.mode === "live"
                  ? "No chats yet. Start a conversation — I'll remember what matters."
                  : "No chats in this sandbox yet."}
            </div>
          )}
          {groupChats(p.chats).map(([group, chats]) => (
            <div key={group} className="mb-2.5">
              <div className="px-2 pb-1 pt-2 text-[10.5px] font-semibold uppercase tracking-[0.06em] text-muted-soft">
                {group}
              </div>
              <div className="space-y-0.5">
                {chats.map((c) => (
                  <ChatRow
                    key={c.id}
                    chat={c}
                    active={c.id === p.activeId}
                    {...p}
                    onSelect={(id) => {
                      p.onSelect(id);
                      p.onCloseMobile?.();
                    }}
                  />
                ))}
              </div>
            </div>
          ))}
        </div>

        {/* Live memory navigation */}
        {p.mode === "live" && (
          <div className="px-2.5 pb-2">
            <button
              onClick={() => {
                p.onOpenMemory();
                p.onCloseMobile?.();
              }}
              aria-current={p.memoryActive ? "page" : undefined}
              className={cx(
                "flex h-9 w-full items-center gap-2.5 rounded-xl px-2.5 text-[13px] transition-all duration-150 cursor-pointer",
                p.memoryActive
                  ? "border border-line bg-elevated font-medium text-fg shadow-[var(--shadow-xs)]"
                  : "border border-transparent text-muted hover:bg-panel-2/80 hover:text-fg",
              )}
            >
              <Brain className={cx("size-4", p.memoryActive ? "text-accent" : "text-muted")} />
              <span>My memory</span>
            </button>
          </div>
        )}

        <AccountMenu {...p} />
      </nav>
    </>
  );
}

function LabSection(p: SidebarProps) {
  return (
    <div className="mb-3 space-y-2 rounded-xl border border-line bg-elevated p-2.5 shadow-[var(--shadow-xs)]">
      <div className="flex items-center justify-between px-0.5">
        <span className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-[0.05em] text-muted">
          <FlaskConical className="size-3.5 text-accent" /> Sandbox
        </span>
      </div>
      <div className="flex gap-1.5">
        <select
          value={p.profileId ?? ""}
          onChange={(e) => p.setProfileId(e.target.value)}
          aria-label="Lab profile"
          className="h-8 min-w-0 flex-1 rounded-lg border border-line bg-bg px-2 text-[12.5px] font-medium text-fg transition-colors hover:border-line-strong focus:border-accent"
        >
          {!p.profiles.length && <option value="">No sandbox yet</option>}
          {p.profiles.map((pr) => (
            <option key={pr.id} value={pr.id}>
              {pr.name}
            </option>
          ))}
        </select>
        <IconButton
          label="New sandbox"
          onClick={p.onNewProfile}
          className="size-8 rounded-lg border border-line bg-bg hover:border-line-strong"
        >
          <Plus className="size-3.5" />
        </IconButton>
      </div>
      <div className="space-y-0.5 pt-0.5">
        {p.presets.map((pr) => (
          <Button
            key={pr.id}
            size="sm"
            variant="ghost"
            className="h-7.5 w-full min-w-0 justify-start px-2 text-[12px] text-muted"
            onClick={() => p.onLoadPreset(pr.id)}
            disabled={!!p.presetStatus || pr.available === false}
            title={pr.description || `Load demo: ${pr.title}`}
          >
            <Sparkles className="size-3 shrink-0 text-accent" />
            <span className="truncate">
              Demo: {pr.title}
              {pr.available === false ? " (no data)" : ""}
            </span>
          </Button>
        ))}
        <Button
          size="sm"
          variant="ghost"
          className="h-7.5 w-full min-w-0 justify-start px-2 text-[12px] text-muted"
          onClick={p.onOpenImportLive}
          disabled={!!p.presetStatus}
        >
          <ArrowRightLeft className="size-3 shrink-0 text-muted" />
          <span className="truncate">Import live chats…</span>
        </Button>
        {p.onOpenEval && (
          <Button
            size="sm"
            variant={p.evalActive ? "secondary" : "ghost"}
            className={cx(
              "h-7.5 w-full min-w-0 justify-start px-2 text-[12px]",
              p.evalActive ? "text-fg font-medium" : "text-muted",
            )}
            onClick={() => {
              p.onOpenEval?.();
              p.onCloseMobile?.();
            }}
          >
            <BarChart3 className={cx("size-3 shrink-0", p.evalActive ? "text-accent" : "text-muted")} />
            <span className="truncate">Evaluation suite</span>
          </Button>
        )}
      </div>
      {p.presetStatus && (
        <div className="flex items-center gap-2 rounded-lg bg-panel px-2 py-1.5 text-[11.5px] text-muted">
          <Spinner className="size-3" />
          <span className="truncate">{p.presetStatus}</span>
        </div>
      )}
    </div>
  );
}

function ChatRow({
  chat,
  active,
  onSelect,
  onRename,
  onDelete,
}: { chat: Chat; active: boolean } & Pick<SidebarProps, "onSelect" | "onRename" | "onDelete">) {
  const [menu, setMenu] = useState(false);
  const [editing, setEditing] = useState(false);
  const [title, setTitle] = useState(chat.title);
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => setTitle(chat.title), [chat.title]);
  useEffect(() => {
    if (!menu) return;
    const close = (e: MouseEvent) => {
      if (!ref.current?.contains(e.target as Node)) setMenu(false);
    };
    document.addEventListener("mousedown", close);
    return () => document.removeEventListener("mousedown", close);
  }, [menu]);

  const writing = chat.write_status === "queued" || chat.write_status === "writing";
  return (
    <div
      ref={ref}
      className={cx(
        "group relative flex items-center rounded-xl transition-colors duration-150",
        active
          ? "bg-elevated text-fg shadow-[var(--shadow-xs)] ring-1 ring-line"
          : "text-muted hover:bg-panel-2/75 hover:text-fg",
      )}
    >
      {editing ? (
        <form
          className="flex flex-1 items-center gap-1 p-1"
          onSubmit={(e) => {
            e.preventDefault();
            setEditing(false);
            if (title.trim()) onRename(chat.id, title.trim());
          }}
        >
          <input
            autoFocus
            value={title}
            onChange={(e) => setTitle(e.target.value)}
            onBlur={() => setEditing(false)}
            className="h-7.5 w-full rounded-lg border border-accent bg-bg px-2 text-[12.5px] text-fg focus:outline-none"
          />
          <IconButton label="Save" type="submit" className="size-7">
            <Check className="size-3.5" />
          </IconButton>
        </form>
      ) : (
        <button
          onClick={() => onSelect(chat.id)}
          className="flex h-8.5 min-w-0 flex-1 items-center gap-2 px-2.5 text-left cursor-pointer"
        >
          <MessageSquare className={cx("size-3.5 shrink-0", active ? "text-accent" : "text-muted-soft")} />
          <span className={cx("truncate text-[12.5px]", active && "font-medium")}>{chat.title}</span>
          {writing && (
            <span title="Saving to memory" className="ml-auto">
              <Spinner className="size-3" />
            </span>
          )}
          {chat.mode === "lab" && chat.ended === 1 && !writing && (
            <span className="ml-auto rounded bg-panel-2 px-1.5 py-0.5 text-[9.5px] font-medium text-muted">
              ended
            </span>
          )}
        </button>
      )}
      {!editing && (
        <IconButton
          label="Chat options"
          onClick={() => setMenu(!menu)}
          className={cx(
            "mr-1 size-6.5 opacity-0 group-hover:opacity-100 focus:opacity-100",
            menu && "opacity-100",
          )}
        >
          <MoreHorizontal className="size-3.5" />
        </IconButton>
      )}
      {menu && (
        <div className="animate-modal absolute right-0 top-9 z-20 w-36 rounded-xl border border-line bg-elevated p-1 shadow-[var(--shadow-md)]">
          <button
            onClick={() => {
              setMenu(false);
              setEditing(true);
            }}
            className="flex w-full items-center gap-2 rounded-lg px-2.5 py-1.5 text-[12.5px] text-fg hover:bg-panel-2/80 cursor-pointer"
          >
            <Pencil className="size-3.5 text-muted" /> Rename
          </button>
          <button
            onClick={() => {
              setMenu(false);
              if (
                confirm(
                  "Delete this chat? Memory already learned from it is kept (use 'Delete my memory' to remove memory).",
                )
              ) {
                onDelete(chat.id);
              }
            }}
            className="flex w-full items-center gap-2 rounded-lg px-2.5 py-1.5 text-[12.5px] text-danger hover:bg-danger-soft cursor-pointer"
          >
            <Trash2 className="size-3.5" /> Delete
          </button>
        </div>
      )}
    </div>
  );
}

function AccountMenu({ user, onLogout, theme, toggleTheme }: SidebarProps) {
  return (
    <div className="flex items-center gap-2 border-t border-line bg-panel/80 px-3 py-2.5">
      <div className="flex min-w-0 flex-1 items-center gap-2.5">
        <span className="flex size-7.5 shrink-0 items-center justify-center rounded-full border border-line bg-elevated text-[11.5px] font-semibold uppercase text-fg shadow-[var(--shadow-xs)]">
          {user.username.slice(0, 1)}
        </span>
        <div className="min-w-0">
          <div className="truncate text-[12.5px] font-medium text-fg">{user.username}</div>
          <div className="text-[10.5px] text-muted">Local workspace</div>
        </div>
      </div>
      <IconButton label={theme === "light" ? "Dark theme" : "Light theme"} onClick={toggleTheme}>
        {theme === "light" ? <Moon className="size-4" /> : <Sun className="size-4" />}
      </IconButton>
      <IconButton label="Log out" onClick={onLogout}>
        <LogOut className="size-4" />
      </IconButton>
    </div>
  );
}
