export type Mode = "live" | "lab";

export interface User {
  id: number;
  username: string;
}

export interface LastWrite {
  session_id?: string;
  nodes?: string[];
  rsum_updated?: boolean;
  error?: string;
  daily?: boolean;
  at?: number;
}

export interface Chat {
  id: number;
  mode: Mode;
  profile_id: string;
  title: string;
  provider: string | null;
  model: string | null;
  engine: string | null;
  write_status: "idle" | "queued" | "writing" | "done" | "error";
  last_write: LastWrite | null;
  ended: number;
  session_count: number;
  message_count: number;
  unwritten: number;
  created_at: string;
  updated_at: string;
}

export interface MemoryItem {
  node_id?: string;
  id?: string;
  category?: string;
  version?: number;
  session_id?: string | number;
  role?: string;
  text?: string;
}

export type TraceEvent = { type: string; t?: number; engine?: string } & Record<string, unknown>;

export interface Message {
  id: number;
  chat_id: number;
  role: "user" | "assistant";
  content: string;
  engine: string | null;
  reply_to: number | null;
  provider: string | null;
  model: string | null;
  usage: { total_calls?: number; cached_calls?: number; prompt_tokens?: number; completion_tokens?: number } | null;
  retrieval: { tokens: number; items: MemoryItem[] } | null;
  trace: TraceEvent[] | null;
  error: string | null;
  latency_ms: number | null;
  created_at: string;
}

export interface ModelInfo {
  id: string;
  status: "ok" | "quota" | "unavailable";
  note: string;
}

export interface ProviderInfo {
  id: string;
  label: string;
  error: string | null;
  models: ModelInfo[];
}

export interface Catalogue {
  providers: ProviderInfo[];
  default: { provider: string | null; model: string | null };
}

export interface ModelChoice {
  provider: string;
  model: string;
}

export interface LabProfile {
  id: string;
  name: string;
  chats: number;
  created_at: string;
}

export interface Preset {
  id: string;
  title: string;
  description: string;
  available: boolean;
  sessions: number;
  questions: { id: string; text: string; expect: string }[];
}

export interface Node {
  node_id: string;
  category: string;
  version: number;
  session_id: string | number;
  text: string;
  delta: string;
  shared_with: string[];
  created_at: string;
}

export interface MemoryView {
  profile: string;
  categories: { name: string; description: string; parent: string | null; status: "active" | "split" | "merged"; merged_into: string | null }[];
  chains: Record<string, Node[]>;
  rsum: { memory: string; history: { session_id: string; memory: string }[] } | null;
  node_count: number;
}

/** A streamed event from the backend (Server-Sent Events). */
export interface StreamEvent {
  event: string;
  data: Record<string, unknown>;
}

/** Fields that can appear on read/write trace events (all optional). */
export interface TraceDetail {
  type: string;
  engine?: string;
  categories?: string[];
  note?: string;
  parse_ok?: boolean;
  mode?: string;
  category?: string;
  node_id?: string;
  score?: number;
  sufficient?: boolean;
  step?: number;
  missing?: string;
  targets?: string[];
  added?: boolean;
  reason?: string;
  removed_sentences?: number;
  tokens?: number;
  nodes?: string[];
  start?: { node_id: string; reason: "anchor" | "newest"; score: number | null }[];
}

/** Data of events streamed by POST /chats/{id}/messages. */
export interface SendEventData {
  engine: string;
  id: number;
  content: string;
  title: string;
  engines: string[];
  text: string;
  message: Message;
  daily?: boolean;
  model_status?: string | null;
  [key: string]: unknown;
}

/** Result of a memory write (End session / Save to memory). */
export interface WriteResult {
  status?: string;
  nodes?: string[];
  rsum_updated?: boolean;
  error?: string;
}

/** Events streamed while loading a demo preset. */
export interface PresetEventData {
  title?: string;
  chat_id: number;
  questions: { text: string }[];
  profile: LabProfile;
}

/** GET /api/write-logs */
export interface WriteLog {
  id: number;
  profile_id: string;
  chat_id: number | null;
  chat_title: string | null;
  session_id: string;
  engine: string;
  status: "done" | "error";
  events: TraceEvent[];
  created_at: string;
}

/** GET /api/stats */
export interface StatsView {
  profile: string;
  engines: {
    engine: string;
    replies: number;
    avg_memory_tokens: number;
    avg_llm_calls: number;
    avg_prompt_tokens: number;
    avg_latency_ms: number;
    cached_share: number;
    total_prompt_tokens: number;
    total_completion_tokens: number;
  }[];
}

// ------------------------------------------------------------------ Eval page
export interface EvalOptions {
  datasets: { id: string; label: string; task: "qa" | "response"; available: boolean }[];
  engines: { id: string; label: string }[];
  active: string | null;
}

export interface EvalEstimate {
  samples: number;
  items: number;
  calls: number;
  tokens: number;
  groq_days: number;
  per_engine: Record<string, { calls: number; tokens: number }>;
}

export interface CI { mean: number; ci: [number, number] }

export interface EngineResult {
  n: number;
  dialogs: number;
  f1?: number | CI;
  bleu1?: number;
  bleu2?: number;
  accuracy?: CI;
  em?: number;
  avg_memory_tokens: number;
  avg_llm_calls: number;
  avg_prompt_tokens: number;
  by_category?: Record<string, EngineResult>;
  retrieval?: { evidence_hit: number | null; evidence_reach: number | null; no_memory_pct: number;
    avg_items_retrieved: number; stop_reasons: Record<string, number> };
}

export interface RunSummary {
  task: "qa" | "response";
  main_metric: "f1" | "accuracy";
  engines: Record<string, EngineResult>;
  pairwise: { a: string; b: string; metric: string; diff: number; ci: [number, number]; n: number; significant: boolean }[];
  errors: number;
  judge?: Record<string, unknown>;
}

export interface EvalRun {
  run_id: string;
  dataset: string;
  engines: string[];
  model: string;
  started_at: string;
  status: "running" | "done" | "stopped" | "quota" | "error" | "unknown";
  done: number | null;
  total: number | null;
  summary?: RunSummary | null;
  log?: string[];
  progress?: { error?: string | null } | null;
}
