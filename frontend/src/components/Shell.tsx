import { BookmarkCheck, History, PanelRight, SkipForward, Square } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, ApiError, stream } from "../lib/api";
import type {
  Catalogue, Chat, LabProfile, MemoryView, Message, Mode, ModelChoice, Preset, PresetEventData, SendEventData,
  StreamEvent, TraceEvent, User, WriteResult,
} from "../lib/types";
import { cx, engineLabel, nodeLabel, store } from "../lib/util";
import { Composer } from "./Composer";
import { Conversation, type PendingReply } from "./Conversation";
import { Inspector } from "./Inspector";
import { EvalPage } from "./EvalPage";
import { MyMemory } from "./MyMemory";
import { ModelPicker } from "./ModelPicker";
import { Sidebar } from "./Sidebar";
import { Button, IconButton, Toasts, type Toast } from "./ui";

const LAB_ENGINES = ["compare", "chainrsum", "rsum", "chainrsum:V9-SPEC", "chainrsum:V9-FLAT", "chainrsum:V1", "chainrsum:V2", "chainrsum:V4",
  "chainrsum:V6", "chainrsum:V7", "chainrsum:V8", "chainrsum:V10", "chainrsum:V11"];
const EMPTY_PENDING: PendingReply = { text: "", trace: [] };

function blankMessage(id: number, chatId: number, content: string): Message {
  return { id, chat_id: chatId, role: "user", content, engine: null, reply_to: null, provider: null, model: null,
    usage: null, retrieval: null, trace: null, error: null, latency_ms: null, created_at: "" };
}

export function Shell({ user, onLogout }: { user: User; onLogout: () => void }) {
  // ------------------------------------------------------------ preferences
  const [mode, setMode] = useState<Mode>(() => store.get("mode", "live"));
  const [theme, setTheme] = useState<"light" | "dark">(() => store.get("theme", "light"));
  const [choice, setChoice] = useState<ModelChoice | null>(() => store.get("model", null));
  const [engine, setEngine] = useState<string>(() => store.get("labEngine", "compare"));
  const [profileId, setProfileId] = useState<string | null>(() => store.get("labProfile", null));
  // Inspector starts open only on wide screens (laptops keep room for the chat)
  const [showInspector, setShowInspector] = useState(() => window.innerWidth >= 1360);
  const [view, setView] = useState<"chat" | "memory" | "eval">("chat"); // Live: My memory; Lab: Evaluation
  const [replay, setReplay] = useState<boolean>(() => store.get("replay", false)); // Lab: Cached replay
  const [inspectorKey, setInspectorKey] = useState(0); // bumped after replies / writes
  const [memoryKey, setMemoryKey] = useState(0); // bumped when a memory write finishes
  useEffect(() => { document.documentElement.dataset.theme = theme; store.set("theme", theme); }, [theme]);
  useEffect(() => store.set("mode", mode), [mode]);
  useEffect(() => store.set("labEngine", engine), [engine]);
  useEffect(() => store.set("replay", replay), [replay]);
  useEffect(() => store.set("labProfile", profileId), [profileId]);
  useEffect(() => { if (choice) store.set("model", choice); }, [choice]);

  // ------------------------------------------------------------------- data
  const [catalogue, setCatalogue] = useState<Catalogue | null>(null);
  const [profiles, setProfiles] = useState<LabProfile[]>([]);
  const [presets, setPresets] = useState<Preset[]>([]);
  const [chats, setChats] = useState<Chat[]>([]);
  const [q, setQ] = useState("");
  const [activeId, setActiveId] = useState<number | null>(null);
  const [messages, setMessages] = useState<Message[]>([]);
  const [pending, setPending] = useState<Record<string, PendingReply> | null>(null);
  const [pendingUser, setPendingUser] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [memory, setMemory] = useState<MemoryView | null>(null);
  const [selectedId, setSelectedId] = useState<number | null>(null);
  const [presetStatus, setPresetStatus] = useState<string | null>(null);
  const [presetQuestions, setPresetQuestions] = useState<Record<number, string[]>>({});
  const [ending, setEnding] = useState(false);
  const [toasts, setToasts] = useState<Toast[]>([]);
  const abortRef = useRef<AbortController | null>(null);
  const keepActiveRef = useRef(false);
  const statusRef = useRef<Map<number, string>>(new Map());

  const toast = useCallback((text: string, tone: Toast["tone"] = "neutral") => {
    const id = Date.now() + Math.random();
    setToasts((t) => [...t, { id, text, tone }]);
    setTimeout(() => setToasts((t) => t.filter((x) => x.id !== id)), 6000);
  }, []);

  const loadModels = useCallback(async () => {
    const cat = await api<Catalogue>("/models");
    setCatalogue(cat);
    setChoice((cur) => {
      const ok = cur && cat.providers.some((p) => p.id === cur.provider && p.models.some((m) => m.id === cur.model));
      return ok ? cur : cat.default.provider && cat.default.model
        ? { provider: cat.default.provider, model: cat.default.model } : null;
    });
  }, []);

  const loadProfiles = useCallback(async () => {
    const list = await api<LabProfile[]>("/lab/profiles");
    setProfiles(list);
    setProfileId((cur) => (cur && list.some((p) => p.id === cur) ? cur : list[0]?.id ?? null));
    return list;
  }, []);

  const loadChats = useCallback(async () => {
    if (mode === "lab" && !profileId) { setChats([]); return; }
    const params = new URLSearchParams({ mode });
    if (mode === "lab" && profileId) params.set("profile_id", profileId);
    if (q.trim()) params.set("q", q.trim());
    const list = await api<Chat[]>(`/chats?${params}`);
    // memory-write notifications: a chat went from queued/writing to done/error
    for (const c of list) {
      const prev = statusRef.current.get(c.id);
      if ((prev === "queued" || prev === "writing") && c.write_status === "done") {
        const nodes = c.last_write?.nodes ?? [];
        if (nodes.length) toast(`Memory updated: ${nodes.map(nodeLabel).join(", ")}`, "ok");
        setMemoryKey((k) => k + 1);
      } else if ((prev === "queued" || prev === "writing") && c.write_status === "error") {
        toast(c.last_write?.daily ? "Couldn't save memory: model's daily limit reached. It will retry later."
          : `Couldn't save memory: ${c.last_write?.error ?? "error"}`, "danger");
      }
      statusRef.current.set(c.id, c.write_status);
    }
    setChats(list);
  }, [mode, profileId, q, toast]);

  const loadMemory = useCallback(async () => {
    if (mode !== "lab" || !profileId) { setMemory(null); return; }
    setMemory(await api<MemoryView>(`/memory?profile_id=${encodeURIComponent(profileId)}`));
  }, [mode, profileId]);

  useEffect(() => {
    loadModels().catch(() => toast("Could not load the model list.", "danger"));
    api<Preset[]>("/lab/presets").then(setPresets).catch(() => {});
  }, [loadModels, toast]);

  useEffect(() => { if (mode === "lab") loadProfiles().catch(() => {}); }, [mode, loadProfiles]);

  // mode / sandbox change: new chat list, fresh conversation (unless a preset selected one)
  useEffect(() => {
    if (keepActiveRef.current) keepActiveRef.current = false;
    else { setActiveId(null); setMessages([]); setSelectedId(null); }
    loadMemory().catch(() => {});
  }, [mode, profileId]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    const t = setTimeout(() => loadChats().catch(() => {}), q ? 250 : 0);
    return () => clearTimeout(t);
  }, [loadChats, q]);

  // poll while any chat is being written to memory (Live auto-write runs in the background)
  const writing = chats.some((c) => c.write_status === "queued" || c.write_status === "writing");
  useEffect(() => {
    if (!writing) return;
    const t = setInterval(() => loadChats().catch(() => {}), 2500);
    return () => clearInterval(t);
  }, [writing, loadChats]);

  // ---------------------------------------------------------------- actions
  async function selectChat(id: number) {
    if (busy) return;
    setView("chat");
    setActiveId(id);
    setPending(null);
    setSelectedId(null);
    try {
      await api(`/chats/${id}/open`, { method: "POST" }); // Live: writes the other chats
      setMessages(await api<Message[]>(`/chats/${id}/messages`));
      loadChats().catch(() => {});
    } catch (e) {
      toast(e instanceof ApiError ? e.message : "Could not open chat", "danger");
    }
  }

  async function ensureProfile(): Promise<string> {
    if (profileId) return profileId;
    const pr = await api<LabProfile>("/lab/profiles", { method: "POST", json: { name: "Sandbox 1" } });
    keepActiveRef.current = false;
    setProfiles((l) => [...l, pr]);
    setProfileId(pr.id);
    return pr.id;
  }

  async function newChat(): Promise<Chat | null> {
    if (busy) return null;
    setView("chat");
    const active = chats.find((c) => c.id === activeId);
    if (active && active.message_count === 0 && messages.length === 0) return active; // reuse empty chat
    const body = mode === "live" ? { mode } : { mode, profile_id: await ensureProfile() };
    const chat = await api<Chat>("/chats", { method: "POST", json: body });
    setActiveId(chat.id);
    setMessages([]);
    setPending(null);
    setSelectedId(null);
    await loadChats();
    return chat;
  }

  async function send(text: string) {
    let chatId = activeId;
    try {
      if (!chatId) chatId = (await newChat())?.id ?? null;
    } catch (e) {
      toast(e instanceof ApiError ? e.message : "Could not create chat", "danger");
      return;
    }
    if (!chatId) return;
    const id = chatId;
    setPendingUser(text);
    setPending({});
    setBusy(true);
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    const body: Record<string, unknown> = { content: text, ...(choice ?? {}) };
    if (mode === "lab") { body.engine = engine; body.replay = replay; }

    const onEvent = (ev: StreamEvent) => {
      const d = ev.data as SendEventData;
      const eng = d.engine;
      switch (ev.event) {
        case "user_message":
          setPendingUser(null);
          setMessages((m) => [...m, blankMessage(d.id, id, d.content)]);
          setChats((cs) => cs.map((c) => (c.id === id ? { ...c, title: d.title } : c)));
          setPending(Object.fromEntries((d.engines as string[]).map((e) => [e, { ...EMPTY_PENDING }])));
          break;
        case "token":
          setPending((p) => ({ ...p, [eng]: { ...(p?.[eng] ?? EMPTY_PENDING), text: (p?.[eng]?.text ?? "") + d.text } }));
          break;
        case "trace": {
          const evt = { ...d } as Record<string, unknown>;
          delete evt.engine;
          setPending((p) => ({ ...p, [eng]: { ...(p?.[eng] ?? EMPTY_PENDING), trace: [...(p?.[eng]?.trace ?? []), evt as TraceEvent] } }));
          break;
        }
        case "reply":
          setMessages((m) => [...m, d.message]);
          setPending((p) => { const n = { ...p }; delete n[eng]; return n; });
          if (d.message.engine?.startsWith("chainrsum")) setSelectedId(d.message.id);
          break;
        case "error":
          setPending((p) => ({ ...p, [eng]: { ...(p?.[eng] ?? EMPTY_PENDING), error: String(d.message), daily: d.daily } }));
          if (d.daily || d.model_status) loadModels().catch(() => {});
          break;
      }
    };

    try {
      await stream(`/chats/${id}/messages`, body, onEvent, ctrl.signal);
    } catch (e) {
      if (!(e instanceof DOMException && e.name === "AbortError"))
        toast(e instanceof ApiError ? e.message : "Connection lost while replying.", "danger");
    } finally {
      abortRef.current = null;
      setPendingUser(null);
      try {
        const msgs = await api<Message[]>(`/chats/${id}/messages`); // authoritative copy
        setMessages(msgs);
      } catch { /* keep streamed copy */ }
      setPending(null);
      setBusy(false);
      setInspectorKey((k) => k + 1);
      loadChats().catch(() => {});
    }
  }

  async function endSession() {
    if (!activeId) return;
    setEnding(true);
    let result: WriteResult = {};
    try {
      await stream(`/chats/${activeId}/end`, { replay: mode === "lab" && replay },
        (ev) => { if (ev.event === "write_done") result = ev.data as WriteResult; });
      if (result.status === "done") {
        const nodes = (result.nodes ?? []).map(nodeLabel).join(", ");
        toast(mode === "lab" ? `Session ended. Memory written: ${nodes || "no new facts"}${result.rsum_updated ? " · Rsum updated" : ""}`
          : `Saved to memory: ${nodes || "no new facts"}`, "ok");
      } else if (result.status === "nothing_to_write") toast("Nothing new to save.", "neutral");
      else if (/Cached replay/i.test(result.error ?? ""))
        toast("Session not saved: this memory write isn't in the replay cache. Turn Cached replay off and click End session again.", "danger");
      else toast(`Memory write failed: ${result.error ?? "error"}`, "danger");
    } catch (e) {
      toast(e instanceof ApiError ? e.message : "Memory write failed", "danger");
    } finally {
      setEnding(false);
      setInspectorKey((k) => k + 1);
      loadChats().catch(() => {});
      loadMemory().catch(() => {});
    }
  }

  async function nextSession() {
    if (activeId && chats.find((c) => c.id === activeId)?.ended === 0 && messages.length) await endSession();
    const pid = await ensureProfile();
    const chat = await api<Chat>("/chats", { method: "POST", json: { mode: "lab", profile_id: pid } });
    setActiveId(chat.id);
    setMessages([]);
    setSelectedId(null);
    await loadChats();
  }

  async function loadPreset(presetId: string) {
    setPresetStatus("Creating sandbox…");
    try {
      await stream(`/lab/presets/${presetId}/load`, { ...(choice ?? {}), replay }, (ev) => {
        const d = ev.data as unknown as PresetEventData;
        if (ev.event === "session_loaded") setPresetStatus(`Writing memory for ${String(d.title).split("· ")[1] ?? d.title}…`);
        if (ev.event === "preset_ready") {
          setPresetQuestions((pq) => ({ ...pq, [d.chat_id]: d.questions.map((x) => x.text) }));
          keepActiveRef.current = true;
          setProfiles((l) => [...l, { ...d.profile, created_at: "" }]);
          setProfileId(d.profile.id);
          setActiveId(d.chat_id);
          setMessages([]);
          setEngine("compare");
          toast(`Demo loaded: 2 sessions written to Rsum and ChainRsum. Try the suggested questions.`, "ok");
        }
      });
    } catch (e) {
      toast(e instanceof ApiError ? e.message : "Could not load demo", "danger");
    } finally {
      setPresetStatus(null);
      setInspectorKey((k) => k + 1);
    }
  }

  async function renameChat(id: number, title: string) {
    await api(`/chats/${id}`, { method: "PATCH", json: { title } }).catch(() => toast("Rename failed", "danger"));
    loadChats().catch(() => {});
  }

  async function deleteChat(id: number) {
    await api(`/chats/${id}`, { method: "DELETE" }).catch(() => toast("Delete failed", "danger"));
    if (id === activeId) { setActiveId(null); setMessages([]); }
    loadChats().catch(() => {});
  }

  async function logout() {
    await api("/auth/logout", { method: "POST" }).catch(() => {});
    onLogout();
  }

  // ------------------------------------------------------------------ view
  const activeChat = chats.find((c) => c.id === activeId) ?? null;
  const showMemory = mode === "live" && view === "memory";
  const showEval = mode === "lab" && view === "eval";
  const noProvider = catalogue !== null && !catalogue.providers.some((p) => p.models.length > 0);
  useEffect(() => {
    const page = showMemory ? "My memory" : showEval ? "Evaluation" : activeChat?.title;
    document.title = page ? `${page} · ChainRsum` : mode === "lab" ? "Lab · ChainRsum" : "ChainRsum";
  }, [showMemory, showEval, activeChat?.title, mode]);
  const profileName = profiles.find((p) => p.id === profileId)?.name;
  const inspectorMsg = useMemo(() => {
    const byId = messages.find((m) => m.id === selectedId);
    if (byId) return byId;
    return [...messages].reverse().find((m) => m.role === "assistant" && m.engine?.startsWith("chainrsum")) ?? null;
  }, [messages, selectedId]);
  const liveTrace = pending && Object.entries(pending).find(([e]) => e.startsWith("chainrsum"))?.[1].trace;
  const trace = liveTrace?.length ? liveTrace : inspectorMsg?.trace ?? [];
  const traceTitle = liveTrace?.length ? "Live: answering now" : inspectorMsg
    ? `${engineLabel(inspectorMsg.engine)} reply to: “${messages.find((m) => m.id === inspectorMsg.reply_to)?.content.slice(0, 60) ?? ""}”`
    : "";
  const suggestions = activeId && messages.length === 0 ? presetQuestions[activeId] : undefined;

  const toolbar = (
    <>
      <ModelPicker catalogue={catalogue} value={choice} onChange={setChoice} />
      {mode === "lab" && (
        <select value={engine} onChange={(e) => setEngine(e.target.value)} aria-label="Engine"
          className="h-8 rounded-lg border-none bg-transparent px-2 text-[13px] text-muted hover:bg-panel-2 hover:text-fg cursor-pointer">
          {LAB_ENGINES.map((e) => (
            <option key={e} value={e}>{e === "compare" ? "Compare: Rsum vs ChainRsum" : engineLabel(e)}</option>
          ))}
        </select>
      )}
    </>
  );

  const empty = mode === "live" ? (
    <div className="flex h-full flex-col items-center justify-center px-6 text-center">
      <h1 className="text-2xl font-semibold">What's on your mind, {user.username}?</h1>
      <p className="mt-2 max-w-md text-[14px] text-muted">
        I remember useful things from your earlier chats — like your work, diet or plans — and keep older versions
        when facts change.
      </p>
      <ol className="mt-8 grid max-w-2xl gap-3 text-left sm:grid-cols-3">
        {[["Chat normally", "Tell me about yourself whenever it comes up."],
          ["Memory saves itself", "When you switch chats (or after 30 min), useful facts are saved."],
          ["You stay in control", "See, export or delete everything in My memory."]].map(([t, d], i) => (
          <li key={t} className="rounded-xl border border-line p-3">
            <span className="text-[11px] font-medium text-muted">{i + 1}</span>
            <div className="text-[13px] font-medium">{t}</div>
            <div className="mt-0.5 text-[12.5px] text-muted">{d}</div>
          </li>
        ))}
      </ol>
    </div>
  ) : (
    <div className="flex h-full flex-col items-center justify-center px-6 text-center">
      <h1 className="text-xl font-semibold">Lab{profileName ? ` · ${profileName}` : ""}</h1>
      <p className="mt-2 max-w-md text-[14px] text-muted">
        Compare the base paper (Rsum) with ChainRsum on the same messages. End a session to write memory, then
        start the next one. Your Live memory is never touched here.
      </p>
      {!profiles.length && presets[0] && (
        <Button variant="primary" className="mt-5" onClick={() => loadPreset(presets[0].id)} loading={!!presetStatus}>
          Load demo: {presets[0].title}
        </Button>
      )}
    </div>
  );

  return (
    <div className="flex h-full">
      <Sidebar user={user} mode={mode} setMode={(m) => { if (!busy) { setMode(m); setView("chat"); } }} chats={chats} activeId={activeId}
        onSelect={selectChat} onNew={() => newChat().catch((e) => toast(String(e), "danger"))} q={q} setQ={setQ}
        onRename={renameChat} onDelete={deleteChat} onLogout={logout} theme={theme}
        toggleTheme={() => setTheme(theme === "light" ? "dark" : "light")}
        profiles={profiles} profileId={profileId} setProfileId={(id) => setProfileId(id)}
        onNewProfile={async () => {
          const pr = await api<LabProfile>("/lab/profiles", { method: "POST", json: { name: `Sandbox ${profiles.length + 1}` } });
          setProfiles((l) => [...l, pr]);
          setProfileId(pr.id);
        }}
        presets={presets} onLoadPreset={loadPreset} presetStatus={presetStatus}
        memoryActive={view === "memory"} onOpenMemory={() => setView("memory")}
        evalActive={view === "eval"} onOpenEval={() => setView("eval")} />

      <main className="flex min-w-0 flex-1 flex-col">
        <header className="flex h-12 shrink-0 items-center gap-2 border-b border-line px-4">
          <h2 className="min-w-0 flex-1 truncate text-[14px] font-medium">
            {showMemory ? "My memory" : showEval ? "Evaluation" : activeChat?.title ?? (mode === "live" ? "New chat" : "Lab")}
          </h2>
          {mode === "live" && !showMemory && activeChat && activeChat.unwritten > 0 && (
            <Button size="sm" variant="ghost" onClick={endSession} loading={ending} title="Write this chat to memory now">
              <BookmarkCheck className="size-4" /> Save to memory
            </Button>
          )}
          {mode === "lab" && !showEval && activeChat && (
            <>
              <Button size="sm" variant="secondary" onClick={endSession} loading={ending}
                disabled={busy || activeChat.unwritten === 0} title="Write this session to Rsum and ChainRsum">
                <Square className="size-3.5" /> End session
              </Button>
              <Button size="sm" variant="secondary" onClick={() => nextSession().catch(() => {})} disabled={busy || ending}>
                <SkipForward className="size-3.5" /> Next session
              </Button>
            </>
          )}
          {mode === "lab" && !showEval && (
            <button role="switch" aria-checked={replay} onClick={() => setReplay(!replay)}
              title="Answer only from saved responses (no API calls). Use it to demo without rate limits."
              className={cx("inline-flex h-8 items-center gap-1.5 rounded-lg border px-2.5 text-[13px] cursor-pointer",
                replay ? "border-accent bg-accent-soft text-accent" : "border-line text-muted hover:bg-panel-2 hover:text-fg")}>
              <History className="size-3.5" /> Cached replay {replay ? "on" : "off"}
            </button>
          )}
          {mode === "lab" && (
            <IconButton label={showInspector ? "Hide inspector" : "Show inspector"} onClick={() => setShowInspector(!showInspector)}
              className={cx(showInspector && "text-fg")}>
              <PanelRight className="size-4" />
            </IconButton>
          )}
        </header>
        {noProvider && (
          <div role="alert" className="border-b border-line bg-panel px-4 py-2 text-[13px]">
            <b>No model provider is available.</b> Add <code>GROQ_API_KEY</code> and/or <code>GOOGLE_API_KEY</code> to
            <code> .env</code> and restart the backend (see README).
          </div>
        )}
        <div className="@container flex-1 overflow-y-auto scroll-thin">
          {showMemory ? (
            <MyMemory chats={chats} refreshKey={memoryKey} onBack={() => setView("chat")}
              onOpenChat={(id) => { selectChat(id); }} toast={toast} />
          ) : showEval ? (
            <EvalPage choice={choice} onBack={() => setView("chat")} toast={toast} />
          ) : (
            <Conversation messages={messages} pending={pending} pendingUser={pendingUser} mode={mode}
              selectedId={inspectorMsg?.id ?? null} onSelect={setSelectedId} empty={empty} />
          )}
        </div>
        {!showMemory && !showEval && (
          <Composer onSend={send} onStop={() => abortRef.current?.abort()} busy={busy} toolbar={toolbar}
            suggestions={suggestions}
            placeholder={mode === "live" ? "Message ChainRsum" : `Message ${engine === "compare" ? "both engines" : engineLabel(engine)}`} />
        )}
      </main>

      {mode === "lab" && showInspector && !showEval && (
        <Inspector memory={memory} trace={trace} used={inspectorMsg?.retrieval?.items ?? []} title={traceTitle}
          profileId={profileId} refreshKey={inspectorKey} />
      )}
      <Toasts toasts={toasts} dismiss={(id) => setToasts((t) => t.filter((x) => x.id !== id))} />
    </div>
  );
}
