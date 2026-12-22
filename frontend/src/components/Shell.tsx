import {
  ArrowRightLeft, BookmarkCheck, FlaskConical, GitFork, Maximize2, Menu, PanelLeftOpen,
  PanelRight, SkipForward, Sparkles, Square,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, ApiError, stream } from "../lib/api";
import { buildQueryHistory, buildReplayFrames } from "../lib/graphUtils";
import type {
  Catalogue, Chat, ImportEventData, LabProfile, MemoryView, Message, Mode, ModelChoice, Preset, PresetEventData,
  SendEventData, StreamEvent, TraceEvent, User, WriteResult,
} from "../lib/types";
import { cx, engineLabel, nodeLabel, store } from "../lib/util";
import { CompareWorkspace } from "./CompareWorkspace";
import { Composer } from "./Composer";
import { Conversation, type PendingReply } from "./Conversation";
import { EvalPage } from "./EvalPage";
import { ImportLiveModal } from "./ImportLiveModal";
import { Inspector } from "./Inspector";
import { ModelPicker } from "./ModelPicker";
import { MyMemory } from "./MyMemory";
import type { InspectedNode } from "./NodeInspectorPanel";
import { Sidebar } from "./Sidebar";
import { Badge, Button, IconButton, LogoMark, Toasts, type Toast } from "./ui";

const LAB_ENGINES = [
  "compare", "chainrsum", "chainrsum:V9-LOCAL", "chainrsum:V9-LOCAL-PURE",
  "rsum", "bm25:5", "flat_rag", "flat_rag:3", "context_only",
  "chainrsum:V9-SPEC", "chainrsum:V9-FLAT", "chainrsum:V1", "chainrsum:V2", "chainrsum:V4",
  "chainrsum:V6", "chainrsum:V7", "chainrsum:V8", "chainrsum:V10", "chainrsum:V10-EXACT", "chainrsum:V11",
];
const EMPTY_PENDING: PendingReply = { text: "", trace: [] };

const LIVE_STARTERS = [
  "I work as an analyst at a bank and just became vegetarian.",
  "What do you remember about my work and diet?",
  "Suggest a quick 20-minute dinner for tonight.",
];

type LayoutPreset = "chat" | "balanced" | "trees";
type LabViewMode = "chat" | "compare" | "cinema";

function blankMessage(id: number, chatId: number, content: string): Message {
  return {
    id,
    chat_id: chatId,
    role: "user",
    content,
    engine: null,
    reply_to: null,
    provider: null,
    model: null,
    usage: null,
    retrieval: null,
    trace: null,
    error: null,
    latency_ms: null,
    created_at: "",
  };
}

export function Shell({ user, onLogout }: { user: User; onLogout: () => void }) {
  // ------------------------------------------------------------ preferences
  const [mode, setMode] = useState<Mode>(() => store.get("mode", "live"));
  const [theme, setTheme] = useState<"light" | "dark">(() => store.get("theme_v2", "dark"));
  const [choice, setChoice] = useState<ModelChoice | null>(() => store.get("model", null));
  const [engine, setEngine] = useState<string>(() => store.get("labEngine", "compare"));
  const [profileId, setProfileId] = useState<string | null>(() => store.get("labProfile", null));

  // Adaptive Lab workspace preferences (Part 2 & Part 3)
  const [layoutPreset, setLayoutPreset] = useState<LayoutPreset>(() => store.get("labPreset", "chat"));
  const [labView, setLabView] = useState<LabViewMode>("chat");
  const [sidebarCollapsed, setSidebarCollapsed] = useState<boolean>(() => store.get("sidebarCollapsed", false));
  const [inspectorWidth, setInspectorWidth] = useState<number>(() => store.get("inspectorWidth", 400));
  const [showInspector, setShowInspector] = useState(true);
  const [mobileMenu, setMobileMenu] = useState(false);
  const [view, setView] = useState<"chat" | "memory" | "eval">("chat");
  const [replay, setReplay] = useState<boolean>(() => store.get("replay", false));
  const [memoryKey, setMemoryKey] = useState(0);
  const [writeKey, setWriteKey] = useState(0);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    store.set("theme_v2", theme);
  }, [theme]);
  useEffect(() => store.set("mode", mode), [mode]);
  useEffect(() => store.set("labEngine", engine), [engine]);
  useEffect(() => store.set("labProfile", profileId), [profileId]);
  useEffect(() => store.set("labPreset", layoutPreset), [layoutPreset]);
  useEffect(() => store.set("sidebarCollapsed", sidebarCollapsed), [sidebarCollapsed]);
  useEffect(() => store.set("inspectorWidth", inspectorWidth), [inspectorWidth]);
  useEffect(() => store.set("replay", replay), [replay]);
  useEffect(() => {
    if (choice) store.set("model", choice);
  }, [choice]);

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
  const [selectedGraphNode, setSelectedGraphNode] = useState<InspectedNode | null>(null);
  const [presetStatus, setPresetStatus] = useState<string | null>(null);
  const [presetQuestions, setPresetQuestions] = useState<Record<number, string[]>>({});
  const [showImportLive, setShowImportLive] = useState(false);
  const [importStatus, setImportStatus] = useState<string | null>(null);
  const [ending, setEnding] = useState(false);
  const [toasts, setToasts] = useState<Toast[]>([]);

  // Shared Replay State (Part 7 & Part 10)
  const [frameIdx, setFrameIdx] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);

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
      return ok
        ? cur
        : cat.default.provider && cat.default.model
          ? { provider: cat.default.provider, model: cat.default.model }
          : null;
    });
  }, []);

  const loadProfiles = useCallback(async () => {
    const list = await api<LabProfile[]>("/lab/profiles");
    setProfiles(list);
    setProfileId((cur) => (cur && list.some((p) => p.id === cur) ? cur : list[0]?.id ?? null));
    return list;
  }, []);

  const loadChats = useCallback(async () => {
    if (mode === "lab" && !profileId) {
      setChats([]);
      return;
    }
    const params = new URLSearchParams({ mode });
    if (mode === "lab" && profileId) params.set("profile_id", profileId);
    if (q.trim()) params.set("q", q.trim());
    const list = await api<Chat[]>(`/chats?${params}`);
    for (const c of list) {
      const prev = statusRef.current.get(c.id);
      if ((prev === "queued" || prev === "writing") && c.write_status === "done") {
        const nodes = c.last_write?.nodes ?? [];
        if (nodes.length) toast(`Memory updated: ${nodes.map(nodeLabel).join(", ")}`, "ok");
        setMemoryKey((k) => k + 1);
        setWriteKey((k) => k + 1);
      } else if ((prev === "queued" || prev === "writing") && c.write_status === "error") {
        toast(
          c.last_write?.daily
            ? "Couldn't save memory: model's daily limit reached. It will retry later."
            : `Couldn't save memory: ${c.last_write?.error ?? "error"}`,
          "danger",
        );
      }
      statusRef.current.set(c.id, c.write_status);
    }
    setChats(list);
  }, [mode, profileId, q, toast]);

  const loadMemory = useCallback(async () => {
    if (mode !== "lab" || !profileId) {
      setMemory(null);
      return;
    }
    setMemory(await api<MemoryView>(`/memory?profile_id=${encodeURIComponent(profileId)}`));
  }, [mode, profileId]);

  useEffect(() => {
    loadModels().catch(() => toast("Could not load the model list.", "danger"));
    api<Preset[]>("/lab/presets").then(setPresets).catch(() => {});
  }, [loadModels, toast]);

  useEffect(() => {
    if (mode === "lab") loadProfiles().catch(() => {});
  }, [mode, loadProfiles]);

  useEffect(() => {
    if (keepActiveRef.current) keepActiveRef.current = false;
    else {
      setActiveId(null);
      setMessages([]);
      setSelectedId(null);
      setSelectedGraphNode(null);
    }
    loadMemory().catch(() => {});
  }, [mode, profileId]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    const t = setTimeout(() => loadChats().catch(() => {}), q ? 250 : 0);
    return () => clearTimeout(t);
  }, [loadChats, q]);

  const writing = chats.some((c) => c.write_status === "queued" || c.write_status === "writing");
  useEffect(() => {
    if (!writing) return;
    const t = setInterval(() => loadChats().catch(() => {}), 2500);
    return () => clearInterval(t);
  }, [writing, loadChats]);

  // ------------------------------------------------------------------ shared query & replay state
  const queryHistory = useMemo(() => buildQueryHistory(messages), [messages]);

  const inspectorMsg = useMemo(() => {
    const byId = messages.find((m) => m.id === selectedId);
    if (byId) return byId;
    return [...messages].reverse().find((m) => m.role === "assistant" && m.engine?.startsWith("chainrsum")) ?? null;
  }, [messages, selectedId]);

  const activeQuery = useMemo(() => {
    if (inspectorMsg?.reply_to) {
      const qMatch = queryHistory.find((qr) => qr.userMsg.id === inspectorMsg.reply_to);
      if (qMatch) return qMatch;
    }
    return queryHistory[queryHistory.length - 1] ?? null;
  }, [queryHistory, inspectorMsg]);

  const liveChainTrace = pending && Object.entries(pending).find(([e]) => e.startsWith("chainrsum"))?.[1].trace;
  const liveStreaming = Boolean(pending && Object.keys(pending).length > 0);
  const trace = useMemo(
    () => (liveChainTrace?.length ? liveChainTrace : activeQuery?.chainMsg?.trace ?? []),
    [liveChainTrace, activeQuery],
  );
  const activeQueryText = pendingUser ?? activeQuery?.userMsg.content ?? "";

  const frames = useMemo(
    () => buildReplayFrames(trace, memory, activeQueryText || undefined, liveStreaming),
    [trace, memory, activeQueryText, liveStreaming],
  );

  // Track real-time SSE progress or jump to final frame on query switch
  const activeSig = `${activeQuery?.userMsg.id ?? "none"}:${trace.length}:${liveStreaming ? "live" : "done"}`;
  const prevSigRef = useRef(activeSig);
  useEffect(() => {
    if (prevSigRef.current !== activeSig) {
      prevSigRef.current = activeSig;
      setPlaying(false);
      setFrameIdx(Math.max(0, frames.length - 1));
    } else if (frameIdx >= frames.length && frames.length > 0) {
      setFrameIdx(frames.length - 1);
    }
  }, [activeSig, frames.length, frameIdx]);

  useEffect(() => {
    if (!playing || frames.length <= 1) return;
    const ms = Math.round(1150 / speed);
    const id = window.setInterval(() => {
      setFrameIdx((cur) => {
        if (cur >= frames.length - 1) {
          setPlaying(false);
          return cur;
        }
        return cur + 1;
      });
    }, ms);
    return () => window.clearInterval(id);
  }, [playing, frames.length, speed]);

  // ------------------------------------------------------------------ layout preset switcher
  function applyPreset(preset: LayoutPreset) {
    setLayoutPreset(preset);
    setLabView("chat");
    setShowInspector(true);
    const avail = Math.max(960, window.innerWidth - (sidebarCollapsed ? 0 : 272));
    if (preset === "chat") {
      setInspectorWidth(400);
    } else if (preset === "balanced") {
      setInspectorWidth(Math.min(Math.floor(avail * 0.52), 620));
    } else {
      setInspectorWidth(Math.min(Math.floor(avail * 0.68), Math.floor(window.innerWidth * 0.72)));
    }
  }

  function selectQueryFromHistory(userMsgId: number) {
    const qRec = queryHistory.find((qr) => qr.userMsg.id === userMsgId);
    if (!qRec) return;
    const target = qRec.chainMsg ?? qRec.rsumMsg;
    if (target) setSelectedId(target.id);
  }

  // ---------------------------------------------------------------- actions
  async function selectChat(id: number) {
    if (busy) return;
    setView("chat");
    setActiveId(id);
    setPending(null);
    setSelectedId(null);
    setSelectedGraphNode(null);
    try {
      await api(`/chats/${id}/open`, { method: "POST" });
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
    setLabView("chat");
    const active = chats.find((c) => c.id === activeId);
    if (active && active.message_count === 0 && messages.length === 0) return active;
    const body = mode === "live" ? { mode } : { mode, profile_id: await ensureProfile() };
    const chat = await api<Chat>("/chats", { method: "POST", json: body });
    setActiveId(chat.id);
    setMessages([]);
    setPending(null);
    setSelectedId(null);
    setSelectedGraphNode(null);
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
    if (mode === "lab") {
      body.engine = engine;
      body.replay = replay;
    }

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
          setPending((p) => ({
            ...p,
            [eng]: { ...(p?.[eng] ?? EMPTY_PENDING), text: (p?.[eng]?.text ?? "") + d.text },
          }));
          break;
        case "trace": {
          const evt = { ...d } as Record<string, unknown>;
          delete evt.engine;
          setPending((p) => ({
            ...p,
            [eng]: { ...(p?.[eng] ?? EMPTY_PENDING), trace: [...(p?.[eng]?.trace ?? []), evt as TraceEvent] },
          }));
          break;
        }
        case "reply":
          setMessages((m) => [...m, d.message]);
          setPending((p) => {
            const n = { ...p };
            delete n[eng];
            return n;
          });
          if (d.message.engine?.startsWith("chainrsum")) setSelectedId(d.message.id);
          break;
        case "error":
          setPending((p) => ({
            ...p,
            [eng]: { ...(p?.[eng] ?? EMPTY_PENDING), error: String(d.message), daily: d.daily },
          }));
          if (d.daily || d.model_status) loadModels().catch(() => {});
          break;
      }
    };

    try {
      await stream(`/chats/${id}/messages`, body, onEvent, ctrl.signal);
    } catch (e) {
      if (!(e instanceof DOMException && e.name === "AbortError")) {
        toast(e instanceof ApiError ? e.message : "Connection lost while replying.", "danger");
      }
    } finally {
      abortRef.current = null;
      setPendingUser(null);
      try {
        const msgs = await api<Message[]>(`/chats/${id}/messages`);
        setMessages(msgs);
      } catch {
        /* keep streamed copy */
      }
      setPending(null);
      setBusy(false);
      setWriteKey((k) => k + 1);
      loadChats().catch(() => {});
    }
  }

  async function endSession() {
    if (!activeId) return;
    setEnding(true);
    let result: WriteResult = {};
    try {
      await stream(`/chats/${activeId}/end`, { replay: mode === "lab" && replay }, (ev) => {
        if (ev.event === "write_done") result = ev.data as WriteResult;
      });
      if (result.status === "done") {
        const nodes = (result.nodes ?? []).map(nodeLabel).join(", ");
        toast(
          mode === "lab"
            ? `Session ended. Memory written: ${nodes || "no new facts"}${result.rsum_updated ? " · Rsum updated" : ""}`
            : `Saved to memory: ${nodes || "no new facts"}`,
          "ok",
        );
      } else if (result.status === "nothing_to_write") toast("Nothing new to save.", "neutral");
      else toast(`Memory write failed: ${result.error ?? "error"}`, "danger");
    } catch (e) {
      toast(e instanceof ApiError ? e.message : "Memory write failed", "danger");
    } finally {
      setEnding(false);
      setWriteKey((k) => k + 1);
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
    setSelectedGraphNode(null);
    setLabView("chat");
    await loadChats();
  }

  async function loadPreset(presetId: string) {
    setPresetStatus("Creating sandbox…");
    setView("chat");
    try {
      await stream(`/lab/presets/${presetId}/load`, { replay, ...(choice ?? {}) }, (ev) => {
        const d = ev.data as unknown as PresetEventData;
        if (ev.event === "session_loaded") {
          setPresetStatus(`Writing memory for ${String(d.title).split("· ")[1] ?? d.title}…`);
        }
        if (ev.event === "preset_ready") {
          setPresetQuestions((pq) => ({ ...pq, [d.chat_id]: d.questions.map((x) => x.text) }));
          keepActiveRef.current = true;
          setProfiles((l) => [...l, { ...d.profile, created_at: "" }]);
          setProfileId(d.profile.id);
          setActiveId(d.chat_id);
          setMessages([]);
          setSelectedId(null);
          setSelectedGraphNode(null);
          setEngine("compare");
          setLabView("chat");
          setWriteKey((k) => k + 1);
          loadMemory().catch(() => {});
          toast("Demo loaded: sessions written to Rsum and ChainRsum. Try the suggested questions.", "ok");
        }
      });
    } catch (e) {
      toast(e instanceof ApiError ? e.message : "Could not load demo", "danger");
    } finally {
      setPresetStatus(null);
    }
  }

  async function importLiveChats(opts: { chatIds: number[]; profileId: string | null; name: string }) {
    setImportStatus("Copying Live chats to sandbox…");
    try {
      await stream(
        "/lab/import-live",
        {
          chat_ids: opts.chatIds,
          profile_id: opts.profileId,
          name: opts.name || undefined,
          ...(choice ?? {}),
        },
        (ev) => {
          const d = ev.data as unknown as ImportEventData;
          if (ev.event === "session_loaded") {
            setImportStatus(`Writing memory for ${String(d.title ?? "chat").replace(/^Live · /, "")}…`);
          }
          if (ev.event === "import_ready") {
            keepActiveRef.current = true;
            setMode("lab");
            setView("chat");
            setLabView("chat");
            setProfiles((l) => (l.some((p) => p.id === d.profile.id) ? l : [...l, { ...d.profile, created_at: "" }]));
            setProfileId(d.profile.id);
            setActiveId(d.chat_id);
            setMessages([]);
            setSelectedId(null);
            setSelectedGraphNode(null);
            setEngine("compare");
            setShowImportLive(false);
            setWriteKey((k) => k + 1);
            toast(
              `Imported ${d.imported_chats} Live chat${d.imported_chats === 1 ? "" : "s"} to Lab sandbox (Live was not altered).`,
              "ok",
            );
            loadChats().catch(() => {});
            loadMemory().catch(() => {});
          }
        },
      );
    } catch (e) {
      toast(e instanceof ApiError ? e.message : "Could not import Live chats", "danger");
    } finally {
      setImportStatus(null);
    }
  }

  async function renameChat(id: number, title: string) {
    await api(`/chats/${id}`, { method: "PATCH", json: { title } }).catch(() => toast("Rename failed", "danger"));
    loadChats().catch(() => {});
  }

  async function deleteChat(id: number) {
    await api(`/chats/${id}`, { method: "DELETE" }).catch(() => toast("Delete failed", "danger"));
    if (id === activeId) {
      setActiveId(null);
      setMessages([]);
    }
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
  const showCompareFull = mode === "lab" && !showEval && (labView === "compare" || labView === "cinema");
  const profileName = profiles.find((p) => p.id === profileId)?.name;

  const activeReply = activeQuery?.chainMsg ?? inspectorMsg;
  const traceTitle = liveStreaming
    ? "Live: executing retrieval…"
    : activeReply
      ? `${engineLabel(activeReply.engine)} · “${activeQuery?.userMsg.content.slice(0, 52) ?? ""}”`
      : "";
  const suggestions = activeId && messages.length === 0 ? presetQuestions[activeId] : undefined;

  const toolbar = (
    <>
      <ModelPicker catalogue={catalogue} value={choice} onChange={setChoice} />
      {mode === "lab" && (
        <>
          <select
            value={engine}
            onChange={(e) => setEngine(e.target.value)}
            aria-label="Engine"
            className="h-8 rounded-lg border border-transparent bg-transparent px-2 text-[12.5px] font-medium text-muted transition-colors hover:border-line hover:bg-panel-2/75 hover:text-fg cursor-pointer"
          >
            {LAB_ENGINES.map((e) => (
              <option key={e} value={e}>
                {e === "compare" ? "Compare: Rsum vs ChainRsum" : engineLabel(e)}
              </option>
            ))}
          </select>
          <label
            title="Answer only from the SQLite response cache (no live LLM quota spent)"
            className="flex items-center gap-1.5 rounded-lg px-2 py-1 text-[12px] text-muted hover:bg-panel-2/60 hover:text-fg cursor-pointer select-none"
          >
            <input
              type="checkbox"
              checked={replay}
              onChange={(e) => setReplay(e.target.checked)}
              className="accent-[var(--accent)]"
            />
            <span>Cached replay</span>
          </label>
        </>
      )}
    </>
  );

  const empty =
    mode === "live" ? (
      <div className="animate-enter mx-auto flex h-full max-w-2xl flex-col items-center justify-center px-6 py-10 text-center">
        <div className="mb-5 flex size-12 items-center justify-center rounded-2xl border border-line bg-elevated shadow-[var(--shadow-sm)]">
          <LogoMark className="size-6 text-fg" />
        </div>
        <h1 className="font-serif text-[36px] leading-[1.12] tracking-[-0.02em] text-fg sm:text-[40px]">
          What’s on your mind, {user.username}?
        </h1>
        <p className="mt-3 max-w-md text-[14px] leading-relaxed text-muted">
          I remember useful facts across conversations — like your work, diet, or routines — and preserve older
          versions whenever things change.
        </p>
        <div className="mt-7 flex flex-wrap justify-center gap-2">
          {LIVE_STARTERS.map((prompt) => (
            <button
              key={prompt}
              type="button"
              disabled={busy}
              onClick={() => send(prompt)}
              className="rounded-full border border-line bg-elevated px-3.5 py-1.5 text-[12.5px] text-muted shadow-[var(--shadow-xs)] transition-all duration-150 hover:-translate-y-0.5 hover:border-line-strong hover:text-fg disabled:opacity-45 cursor-pointer"
            >
              {prompt}
            </button>
          ))}
        </div>
      </div>
    ) : (
      <div className="animate-enter mx-auto flex h-full max-w-xl flex-col items-center justify-center px-6 py-10 text-center">
        <div className="mb-4 inline-flex items-center gap-1.5 rounded-full border border-accent/25 bg-accent-soft px-3 py-1 text-[11.5px] font-medium text-accent">
          <FlaskConical className="size-3.5" />
          <span>{profileName ?? "Research Sandbox"}</span>
        </div>
        <h1 className="font-serif text-[34px] leading-[1.12] tracking-[-0.02em] text-fg">
          Memory Observability Lab
        </h1>
        <p className="mt-2.5 max-w-md text-[13.5px] leading-relaxed text-muted">
          Compare paper-faithful <strong>Rsum</strong> side by side against <strong>ChainRsum</strong>, inspect
          spatial knowledge graphs, and replay every retrieval step.
        </p>
        <div className="mt-6 flex flex-wrap items-center justify-center gap-2.5">
          {presets[0] && (
            <Button
              variant="primary"
              onClick={() => loadPreset(presets[0].id)}
              loading={!!presetStatus}
              className="rounded-xl px-4"
            >
              <Sparkles className="size-3.5" /> Load demo: {presets[0].title}
            </Button>
          )}
          <Button
            variant="secondary"
            onClick={() => setShowImportLive(true)}
            disabled={!!presetStatus}
            className="rounded-xl px-4"
          >
            <ArrowRightLeft className="size-3.5" /> Import live chats…
          </Button>
        </div>
      </div>
    );

  return (
    <div className="flex h-full overflow-hidden">
      <Sidebar
        user={user}
        mode={mode}
        setMode={(m) => {
          if (!busy) {
            setMode(m);
            setView("chat");
            setLabView("chat");
          }
        }}
        chats={chats}
        activeId={activeId}
        onSelect={selectChat}
        onNew={() => newChat().catch((e) => toast(String(e), "danger"))}
        q={q}
        setQ={setQ}
        onRename={renameChat}
        onDelete={deleteChat}
        onLogout={logout}
        theme={theme}
        toggleTheme={() => setTheme(theme === "light" ? "dark" : "light")}
        profiles={profiles}
        profileId={profileId}
        setProfileId={(id) => setProfileId(id)}
        onNewProfile={async () => {
          const pr = await api<LabProfile>("/lab/profiles", {
            method: "POST",
            json: { name: `Sandbox ${profiles.length + 1}` },
          });
          setProfiles((l) => [...l, pr]);
          setProfileId(pr.id);
        }}
        presets={presets}
        onLoadPreset={loadPreset}
        presetStatus={presetStatus}
        onOpenImportLive={() => setShowImportLive(true)}
        evalActive={showEval}
        onOpenEval={() => {
          setLabView("chat");
          setView("eval");
        }}
        memoryActive={view === "memory"}
        onOpenMemory={() => setView("memory")}
        mobileOpen={mobileMenu}
        onCloseMobile={() => setMobileMenu(false)}
        collapsed={sidebarCollapsed}
        onToggleCollapse={() => setSidebarCollapsed(true)}
      />

      <main className="flex min-w-0 flex-1 flex-col">
        <header className="surface-glass sticky top-0 z-10 flex h-13 shrink-0 items-center gap-2 border-b border-line px-4">
          <IconButton label="Open menu" onClick={() => setMobileMenu(true)} className="md:hidden">
            <Menu className="size-4" />
          </IconButton>

          {sidebarCollapsed && (
            <IconButton
              label="Expand sidebar"
              onClick={() => setSidebarCollapsed(false)}
              className="hidden md:inline-flex"
            >
              <PanelLeftOpen className="size-4" />
            </IconButton>
          )}

          <div className="flex min-w-0 flex-1 items-center gap-2">
            <h2 className="truncate text-[13.5px] font-semibold tracking-[-0.01em] text-fg">
              {showMemory
                ? "My memory"
                : showEval
                  ? "Evaluation Suite"
                  : showCompareFull
                    ? "Compare Trees"
                    : activeChat?.title ?? (mode === "live" ? "New chat" : "Lab workspace")}
            </h2>
            {mode === "lab" && profileName && (
              <Badge tone="accent" className="hidden sm:inline-flex">
                {profileName}
              </Badge>
            )}
          </div>

          {mode === "live" && !showMemory && activeChat && activeChat.unwritten > 0 && (
            <Button
              size="sm"
              variant="secondary"
              onClick={endSession}
              loading={ending}
              title="Write this chat to memory now"
            >
              <BookmarkCheck className="size-3.5 text-accent" />
              <span className="hidden sm:inline">Save to memory</span>
            </Button>
          )}

          {mode === "lab" && !showCompareFull && !showEval && (
            <>
              {/* Layout Presets: CHAT | BALANCED | TREES (Part 2) */}
              <div
                role="group"
                aria-label="Workspace layout"
                className="hidden items-center rounded-xl border border-line bg-panel p-0.5 text-[11px] font-semibold sm:inline-flex"
              >
                {(
                  [
                    ["chat", "CHAT"],
                    ["balanced", "BALANCED"],
                    ["trees", "TREES"],
                  ] as const
                ).map(([p, label]) => (
                  <button
                    key={p}
                    type="button"
                    onClick={() => applyPreset(p)}
                    className={cx(
                      "rounded-lg px-2 py-1 tracking-[0.03em] transition-all cursor-pointer",
                      layoutPreset === p && showInspector
                        ? "bg-elevated text-fg shadow-[var(--shadow-xs)]"
                        : "text-muted hover:text-fg",
                    )}
                  >
                    {label}
                  </button>
                ))}
              </div>

              {activeChat && (
                <div className="flex items-center gap-1.5">
                  <Button
                    size="sm"
                    variant="secondary"
                    onClick={endSession}
                    loading={ending}
                    disabled={busy || activeChat.unwritten === 0}
                    title="Write this session to Rsum and ChainRsum"
                  >
                    <Square className="size-3" />
                    <span className="hidden md:inline">End session</span>
                  </Button>
                  <Button
                    size="sm"
                    variant="secondary"
                    onClick={() => nextSession().catch(() => {})}
                    disabled={busy || ending}
                  >
                    <SkipForward className="size-3.5" />
                    <span className="hidden md:inline">Next session</span>
                  </Button>
                </div>
              )}

              <Button
                size="sm"
                variant="primary"
                onClick={() => setLabView("compare")}
                title="Open Full-Width Compare Trees"
              >
                <GitFork className="size-3.5" />
                <span className="hidden lg:inline">Compare Trees</span>
              </Button>

              <IconButton
                label="Presentation mode"
                onClick={() => setLabView("cinema")}
                className="hidden sm:inline-flex"
              >
                <Maximize2 className="size-4" />
              </IconButton>

              <IconButton
                label={showInspector ? "Hide inspector" : "Show inspector"}
                onClick={() => setShowInspector(!showInspector)}
                className={cx(showInspector && "bg-panel-2 text-fg")}
              >
                <PanelRight className="size-4" />
              </IconButton>
            </>
          )}
        </header>

        <div className="flex-1 overflow-y-auto scroll-thin">
          {showMemory ? (
            <MyMemory
              chats={chats}
              refreshKey={memoryKey}
              onBack={() => setView("chat")}
              onOpenChat={(id) => {
                selectChat(id);
              }}
              onTestInLab={() => setShowImportLive(true)}
              toast={toast}
            />
          ) : showEval ? (
            <EvalPage choice={choice} onBack={() => setView("chat")} toast={toast} />
          ) : showCompareFull ? (
            <CompareWorkspace
              cinema={labView === "cinema"}
              onBackToChat={() => setLabView("chat")}
              onToggleCinema={() => setLabView((v) => (v === "cinema" ? "compare" : "cinema"))}
              memory={memory}
              queryHistory={queryHistory}
              activeQuery={activeQuery}
              onSelectQuery={selectQueryFromHistory}
              frames={frames}
              frameIdx={frameIdx}
              onFrameIdx={(i) => {
                setPlaying(false);
                setFrameIdx(i);
              }}
              playing={playing}
              onTogglePlay={() => {
                if (playing) setPlaying(false);
                else if (frameIdx >= frames.length - 1) {
                  setFrameIdx(0);
                  setPlaying(true);
                } else {
                  setPlaying(true);
                }
              }}
              onRestart={() => {
                setFrameIdx(0);
                setPlaying(true);
              }}
              speed={speed}
              onSpeedChange={setSpeed}
              liveStreaming={liveStreaming}
              used={activeQuery?.chainMsg?.retrieval?.items ?? []}
              selectedNode={selectedGraphNode}
              onSelectNode={setSelectedGraphNode}
            />
          ) : (
            <Conversation
              messages={messages}
              pending={pending}
              pendingUser={pendingUser}
              mode={mode}
              selectedId={inspectorMsg?.id ?? null}
              onSelect={setSelectedId}
              empty={empty}
            />
          )}
        </div>

        {!showMemory && !showEval && !showCompareFull && (
          <Composer
            onSend={send}
            onStop={() => abortRef.current?.abort()}
            busy={busy}
            toolbar={toolbar}
            suggestions={suggestions}
            placeholder={
              mode === "live"
                ? "Message ChainRsum…"
                : `Message ${engine === "compare" ? "Rsum & ChainRsum" : engineLabel(engine)}…`
            }
          />
        )}
      </main>

      {mode === "lab" && !showCompareFull && !showEval && showInspector && (
        <Inspector
          width={inspectorWidth}
          onResizeWidth={setInspectorWidth}
          dualMode={layoutPreset === "trees" || inspectorWidth >= 600}
          onOpenCompareTrees={() => setLabView("compare")}
          onOpenCinema={() => setLabView("cinema")}
          onCloseMobile={() => setShowInspector(false)}
          memory={memory}
          queryHistory={queryHistory}
          activeQuery={activeQuery}
          onSelectQuery={selectQueryFromHistory}
          trace={trace}
          frames={frames}
          frameIdx={frameIdx}
          onFrameIdx={(i) => {
            setPlaying(false);
            setFrameIdx(i);
          }}
          playing={playing}
          onTogglePlay={() => {
            if (playing) setPlaying(false);
            else if (frameIdx >= frames.length - 1) {
              setFrameIdx(0);
              setPlaying(true);
            } else {
              setPlaying(true);
            }
          }}
          onRestart={() => {
            setFrameIdx(0);
            setPlaying(true);
          }}
          speed={speed}
          onSpeedChange={setSpeed}
          liveStreaming={liveStreaming}
          used={activeQuery?.chainMsg?.retrieval?.items ?? []}
          title={traceTitle}
          selectedNode={selectedGraphNode}
          onSelectNode={setSelectedGraphNode}
          profileId={profileId}
          writeRefreshKey={writeKey}
        />
      )}

      <ImportLiveModal
        open={showImportLive}
        onClose={() => setShowImportLive(false)}
        profiles={profiles}
        currentProfileId={profileId}
        importingStatus={importStatus}
        onImport={importLiveChats}
      />

      <Toasts toasts={toasts} dismiss={(id) => setToasts((t) => t.filter((x) => x.id !== id))} />
    </div>
  );
}
