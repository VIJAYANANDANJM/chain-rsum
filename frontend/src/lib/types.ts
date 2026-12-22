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
  usage: { total_calls?: number; prompt_tokens?: number; completion_tokens?: number } | null;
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
  description?: string;
  available?: boolean;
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

export interface MemoryCategory {
  name: string;
  description: string;
  parent?: string | null;
  status?: "active" | "split" | "merged";
  merged_into?: string | null;
}

export interface MemoryView {
  profile: string;
  categories: MemoryCategory[];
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
  action?: string;
  assigned_to?: string;
  via?: string;
  nearest?: string;
  gamma?: number;
  similarity?: number;
  label?: string;
  version?: number;
  sentences?: number;
  split?: boolean;
  subtopics?: string[];
  children?: string[];
  source?: string;
  into?: string;
  facts?: { category: string; speaker: string; fact: string }[];
  delta?: string;
  text?: string;
  judge_source?: "local" | "llm";
  [key: string]: unknown;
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

/** Events streamed while exporting Live chats into a Lab sandbox. */
export interface ImportEventData {
  title?: string;
  chat_id: number;
  imported_chats: number;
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

export interface RetrievalStats {
  n: number;
  mrr: number | null;
  recall_at_k: Record<string, number | null>;
  ndcg_at_k: Record<string, number | null>;
  na_reason?: string | null;
}

export interface QACategoryStats {
  n: number;
  contains: number;
  em: number;
  f1: number;
  abstained: number;
}

export interface QAStats {
  n: number;
  contains: number;
  em: number;
  f1: number;
  abstained: number;
  by_category: Record<string, QACategoryStats>;
}

export interface EngineResult {
  n: number;
  n_errors?: number;
  n_total?: number;
  n_answer_quality?: number;
  dialogs: number;
  f1?: number | null;
  bleu1?: number | null;
  bleu2?: number | null;
  bertscore_f1?: number | null;
  qa?: QAStats | null;
  retrieval?: RetrievalStats | null;
  factual?: { n: number; precision: number | null; recall: number | null; f1: number | null; na_reason?: string | null };
  hallucination?: { n: number; rate: number | null; micro_rate?: number | null; na_reason?: string | null };
  knowledge_updates?: { n: number; accuracy: number | null; na_reason?: string | null };
  avg_memory_tokens: number | null;
  avg_llm_calls_per_reply: number | null;
  avg_prompt_tokens_per_reply: number | null;
  avg_pred_words?: number | null;
  avg_ref_words?: number | null;
  stop_reasons?: Record<string, number>;
}

export interface StatComparison {
  n: number;
  status: string;
  lower_is_better: boolean;
  baseline_mean: number | null;
  candidate_mean: number | null;
  mean_diff: number | null;
  relative_improvement_pct: number | null;
  t_stat: number | null;
  p_value: number | null;
  ci_95_t: [number, number] | null;
  ci_95_bootstrap: [number, number] | null;
  direction: string;
  significant: boolean | null;
}

export interface RunSummary {
  task: "qa" | "response";
  meta?: { dataset?: string; ks?: number[]; baseline?: string };
  engines: Record<string, EngineResult>;
  stats_vs_baseline?: {
    baseline: string;
    status: string;
    comparisons: Record<string, Record<string, StatComparison>>;
  };
  judge?: {
    single?: Record<string, { mean: number; lo: number; hi: number; n: number }>;
    pairwise?: Record<string, { a: number; b: number; tie: number; n: number; a_win_rate: number }>;
    qa?: Record<string, { accuracy: number; by_category: Record<string, number> }>;
    qa_premature_stop_rate?: number;
    audit?: Record<string, { fabricated_pct: number; incorrect_pct: number; missing_per_memory: number }>;
  };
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

export interface LocalJudgeHeadMetrics {
  accuracy: number;
  f1: number;
  brier: number;
  n_examples: number;
  positives: number;
  eval_mode: "holdout" | "in_sample";
  eval_n: number;
}

export interface LocalJudgeStatus {
  path: string;
  trained: boolean;
  embed_model?: string;
  trained_on_rows?: number;
  created_at?: string;
  heads?: Record<string, LocalJudgeHeadMetrics>;
  log_counts: { P_sel: number; P_suf: number; P_nbr: number; total: number };
  error?: string;
}
