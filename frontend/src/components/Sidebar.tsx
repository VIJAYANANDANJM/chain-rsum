import { BarChart3, Brain, Check, FlaskConical, LogOut, Moon, MoreHorizontal, Pencil, Plus, Search, Sun, Trash2 } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import type { Chat, LabProfile, Mode, Preset, User } from "../lib/types";
import { cx, groupChats } from "../lib/util";
import { Button, IconButton, Spinner } from "./ui";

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
  memoryActive: boolean;
  onOpenMemory: () => void;
  evalActive: boolean;
  onOpenEval: () => void;
}

export function Sidebar(p: SidebarProps) {
  return (
    <nav className="flex h-full w-[264px] shrink-0 flex-col border-r border-line bg-panel" aria-label="Chats">
      <div className="p-3 pb-2">
        <div className="mb-3 flex items-center gap-2 px-1">
          <div className="flex size-6 items-center justify-center rounded-md bg-fg text-bg">
            <svg viewBox="0 0 32 32" className="size-4" aria-hidden><circle cx="10" cy="16" r="3.5" fill="currentColor" /><circle cx="22" cy="16" r="3.5" fill="currentColor" /><rect x="12" y="15" width="8" height="2" fill="currentColor" /></svg>
          </div>
          <span className="text-[15px] font-semibold">ChainRsum</span>
        </div>
        <div role="tablist" aria-label="Mode" className="mb-3 grid grid-cols-2 rounded-lg bg-panel-2 p-0.5">
          {(["live", "lab"] as const).map((m) => (
            <button key={m} role="tab" aria-selected={p.mode === m} onClick={() => p.setMode(m)}
              className={cx("h-7 rounded-md text-[13px] font-medium cursor-pointer",
                p.mode === m ? "bg-bg text-fg shadow-[0_0_0_1px_var(--border)]" : "text-muted hover:text-fg")}>
              {m === "live" ? "Live" : "Lab"}
            </button>
          ))}
        </div>
        {p.mode === "lab" && <LabSection {...p} />}
        <Button variant="secondary" className="w-full justify-start" onClick={p.onNew}>
          <Plus className="size-4" /> New chat
        </Button>
        <div className="mt-2 flex items-center gap-2 rounded-lg px-2 text-muted focus-within:bg-bg focus-within:ring-1 focus-within:ring-line">
          <Search className="size-3.5" />
          <input value={p.q} onChange={(e) => p.setQ(e.target.value)} placeholder="Search chats"
            aria-label="Search chats" className="h-8 w-full bg-transparent text-[13px] text-fg focus:outline-none" />
        </div>
      </div>
      <div className="flex-1 overflow-y-auto scroll-thin px-2 pb-2">
        {p.chats.length === 0 && (
          <p className="px-2 py-4 text-[13px] text-muted">
            {p.q ? "No chats match." : p.mode === "live" ? "No chats yet. Start one — I'll remember what matters."
              : "No chats in this sandbox."}
          </p>
        )}
        {groupChats(p.chats).map(([group, chats]) => (
          <div key={group} className="mb-2">
            <div className="px-2 pb-1 pt-2 text-[11px] font-medium text-muted">{group}</div>
            {chats.map((c) => <ChatRow key={c.id} chat={c} active={c.id === p.activeId} {...p} />)}
          </div>
        ))}
      </div>
      {p.mode === "lab" && (
        <div className="px-2 pb-2">
          <button onClick={p.onOpenEval} aria-current={p.evalActive ? "page" : undefined}
            className={cx("flex h-9 w-full items-center gap-2 rounded-lg px-2 text-[13px] cursor-pointer",
              p.evalActive ? "bg-panel-2 font-medium" : "text-muted hover:bg-panel-2 hover:text-fg")}>
            <BarChart3 className="size-4" /> Evaluation
          </button>
        </div>
      )}
      {p.mode === "live" && (
        <div className="px-2 pb-2">
          <button onClick={p.onOpenMemory} aria-current={p.memoryActive ? "page" : undefined}
            className={cx("flex h-9 w-full items-center gap-2 rounded-lg px-2 text-[13px] cursor-pointer",
              p.memoryActive ? "bg-panel-2 font-medium" : "text-muted hover:bg-panel-2 hover:text-fg")}>
            <Brain className="size-4" /> My memory
          </button>
        </div>
      )}
      <AccountMenu {...p} />
    </nav>
  );
}

function LabSection(p: SidebarProps) {
  return (
    <div className="mb-3 space-y-2 rounded-lg border border-line bg-bg p-2">
      <div className="flex items-center gap-1.5 text-[12px] font-medium text-muted">
        <FlaskConical className="size-3.5" /> Sandbox memory
      </div>
      <div className="flex gap-1">
        <select value={p.profileId ?? ""} onChange={(e) => p.setProfileId(e.target.value)} aria-label="Lab profile"
          className="h-8 min-w-0 flex-1 rounded-md border border-line bg-bg px-2 text-[13px]">
          {!p.profiles.length && <option value="">No sandbox yet</option>}
          {p.profiles.map((pr) => <option key={pr.id} value={pr.id}>{pr.name}</option>)}
        </select>
        <IconButton label="New sandbox" onClick={p.onNewProfile}><Plus className="size-4" /></IconButton>
      </div>
      <details className="group" open={!p.profiles.length}>
        <summary className="cursor-pointer list-none px-1 text-[12px] text-muted hover:text-fg">
          <span className="group-open:hidden">▸</span><span className="hidden group-open:inline">▾</span> Load a demo
        </summary>
        <div className="mt-1 space-y-1">
          {p.presets.map((pr) => (
            <button key={pr.id} onClick={() => p.onLoadPreset(pr.id)} disabled={!!p.presetStatus || !pr.available}
              title={pr.description}
              className="block w-full rounded-md px-2 py-1.5 text-left hover:bg-panel-2 disabled:cursor-not-allowed disabled:opacity-50 cursor-pointer">
              <span className="block truncate text-[12.5px] font-medium">{pr.title}</span>
              <span className="line-clamp-2 text-[11.5px] text-muted">{pr.available ? pr.description : "Needs the dataset (see README)."}</span>
            </button>
          ))}
        </div>
      </details>
      {p.presetStatus && (
        <div className="flex items-center gap-2 px-1 text-[12px] text-muted"><Spinner className="size-3" />{p.presetStatus}</div>
      )}
    </div>
  );
}

function ChatRow({ chat, active, onSelect, onRename, onDelete }:
  { chat: Chat; active: boolean } & Pick<SidebarProps, "onSelect" | "onRename" | "onDelete">) {
  const [menu, setMenu] = useState(false);
  const [editing, setEditing] = useState(false);
  const [title, setTitle] = useState(chat.title);
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => setTitle(chat.title), [chat.title]);
  useEffect(() => {
    if (!menu) return;
    const close = (e: MouseEvent) => { if (!ref.current?.contains(e.target as Node)) setMenu(false); };
    document.addEventListener("mousedown", close);
    return () => document.removeEventListener("mousedown", close);
  }, [menu]);

  const writing = chat.write_status === "queued" || chat.write_status === "writing";
  return (
    <div ref={ref} className={cx("group relative flex items-center rounded-lg", active ? "bg-panel-2" : "hover:bg-panel-2")}>
      {editing ? (
        <form className="flex flex-1 items-center gap-1 px-1" onSubmit={(e) => {
          e.preventDefault(); setEditing(false); if (title.trim()) onRename(chat.id, title.trim());
        }}>
          <input autoFocus value={title} onChange={(e) => setTitle(e.target.value)} onBlur={() => setEditing(false)}
            className="h-8 w-full rounded-md border border-line bg-bg px-2 text-[13px] focus:outline-none" />
          <IconButton label="Save" type="submit"><Check className="size-3.5" /></IconButton>
        </form>
      ) : (
        <button onClick={() => onSelect(chat.id)} className="flex h-9 min-w-0 flex-1 items-center gap-2 px-2 text-left cursor-pointer">
          <span className="truncate text-[13px]">{chat.title}</span>
          {writing && <span title="Saving to memory" className="ml-auto"><Spinner className="size-3" /></span>}
          {chat.mode === "lab" && chat.ended === 1 && <span className="ml-auto text-[10px] text-muted">ended</span>}
        </button>
      )}
      {!editing && (
        <IconButton label="Chat options" onClick={() => setMenu(!menu)}
          className={cx("mr-0.5 size-7 opacity-0 group-hover:opacity-100 focus:opacity-100", menu && "opacity-100")}>
          <MoreHorizontal className="size-4" />
        </IconButton>
      )}
      {menu && (
        <div className="absolute right-0 top-9 z-20 w-36 rounded-lg border border-line bg-bg p-1 shadow-sm">
          <button onClick={() => { setMenu(false); setEditing(true); }}
            className="flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-[13px] hover:bg-panel-2 cursor-pointer">
            <Pencil className="size-3.5" /> Rename
          </button>
          <button onClick={() => {
            setMenu(false);
            if (confirm("Delete this chat? Memory already learned from it is kept (use 'Delete my memory' to remove memory)."))
              onDelete(chat.id);
          }} className="flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-[13px] text-danger hover:bg-panel-2 cursor-pointer">
            <Trash2 className="size-3.5" /> Delete
          </button>
        </div>
      )}
    </div>
  );
}

function AccountMenu({ user, onLogout, theme, toggleTheme }: SidebarProps) {
  return (
    <div className="flex items-center gap-1 border-t border-line p-2">
      <div className="flex min-w-0 flex-1 items-center gap-2 px-1">
        <span className="flex size-7 shrink-0 items-center justify-center rounded-full bg-panel-2 text-[12px] font-medium uppercase">
          {user.username.slice(0, 1)}
        </span>
        <span className="truncate text-[13px]">{user.username}</span>
      </div>
      <IconButton label={theme === "light" ? "Dark theme" : "Light theme"} onClick={toggleTheme}>
        {theme === "light" ? <Moon className="size-4" /> : <Sun className="size-4" />}
      </IconButton>
      <IconButton label="Log out" onClick={onLogout}><LogOut className="size-4" /></IconButton>
    </div>
  );
}
