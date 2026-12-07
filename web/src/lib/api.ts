import { session, settings, type User } from "./settings";

// ── Types (mirror spam_detection/api_server.py) ──────────────────────────────

export interface Signals {
  spam_keywords: string[];
  urgency_keywords: string[];
  phishing_keywords: string[];
  url_count: number;
  caps_ratio: number;
  exclamations: number;
}

export interface Classification {
  label: "SPAM" | "HAM";
  confidence: number;
  spam_prob: number;
  ham_prob: number;
  action: string;
  /** Too little English text for the model to judge. Labelled spam only when evidence is set. */
  low_evidence?: boolean;
  /** Why an unreadable email still looks like phishing, e.g. "links to r2.dev". */
  evidence?: string;
  inference_ms?: number;
  signals?: Signals;
}

export interface CheckSignal {
  name: string;
  weight: number;
  description: string;
}

export interface CheckResult {
  input: string;
  type: string;
  verdict: string;
  risk_score: number;
  signals: CheckSignal[];
  error: string | null;
  ocr_text?: string;
}

export interface PredictionRow {
  ts: string;
  email_id: string;
  label: "SPAM" | "HAM";
  spam_prob: number;
  confidence: number;
  response_ms: number;
  text_len: number;
  model_type: string;
  correct_label: string | null;
}

export interface Stats {
  period_days: number;
  total: number;
  spam: number;
  ham: number;
  spam_rate: number | null;
  avg_confidence: number | null;
  avg_response_ms: number | null;
  p95_response_ms: number | null;
  labelled: number;
  accuracy: number | null;
  last_prediction: PredictionRow | null;
  confidence_distribution: { range: string; count: number }[];
  daily: { date: string; total: number; spam: number; ham: number }[];
  recent: PredictionRow[];
}

export interface ModelMetrics {
  evaluated_at: string;
  test_samples: number;
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  auc: number;
}

export interface ModelInfo {
  model_type: string;
  architecture: string;
  trained: boolean;
  file_modified_at: string | null;
  fingerprint: string | null;
  metrics: ModelMetrics | null;
  dataset: { file: string; total: number | null; spam: number | null; ham: number | null };
  max_sequence_length: number;
  loaded: boolean;
}

export interface Health {
  status: "ok" | "model_not_loaded";
  model_type: string;
  timestamp: string;
}

export interface FeedbackStats {
  total: number;
  pending?: number;
  wrong_only?: number;
  false_positives?: number;
  false_negatives?: number;
}

export interface RetrainRun {
  status: string;
  timestamp: string;
  model_type: string;
  samples_used?: number;
  dataset_size?: number;
  elapsed_sec?: number;
  error?: string;
  /** Why the quality gate refused the model. */
  reason?: string;
  metrics?: { accuracy: number; f1: number; precision: number; recall: number; auc: number };
}

export interface LogEvent {
  ts: string;
  level: "INFO" | "WARN" | "ERROR";
  source: string;
  message: string;
}

export interface Notification {
  ts: string;
  title: string;
  body: string;
  type: "success" | "danger" | "warning" | "info";
}

export interface ApiKeyRow {
  name: string;
  created: string;
  requests: number;
  active: boolean;
}

export interface ScannedEmail {
  id: string;
  subject: string;
  from: string;
  snippet: string;
  /** The text the model scored. Missing from a workflow imported before this field. */
  text?: string;
  verdict: string;
  confidence: number;
  risk: number;
  date: string;
}

/** The signed-in account's own Gmail connection. */
export interface GmailStatus {
  /** Whether the server has a Google OAuth client set up at all. */
  configured: boolean;
  connected: boolean;
  address: string | null;
  connected_at: string | null;
  checked_at: string | null;
  /** Set when Google ended the connection; the person must connect again. */
  problem: string | null;
}

// ── Errors ───────────────────────────────────────────────────────────────────

export type ApiErrorKind = "unreachable" | "unauthorized" | "loading" | "timeout" | "http" | "workflow";

/** A failure with a message that says what to go and fix. */
export class ApiError extends Error {
  kind: ApiErrorKind;
  constructor(kind: ApiErrorKind, message: string) {
    super(message);
    this.kind = kind;
  }
}

export function errorMessage(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

// ── Core request ─────────────────────────────────────────────────────────────

async function request<T>(path: string, init: { method?: string; body?: unknown; timeoutMs?: number } = {}): Promise<T> {
  const { apiUrl } = settings.get();
  // Signing in or up never carries the current session: a wrong password on
  // the sign-in page must not end the session you already have.
  const signingIn = path === "/auth/login" || path === "/auth/register";
  const token = signingIn ? undefined : session.get()?.token;
  const headers: Record<string, string> = {};
  if (init.body !== undefined) headers["Content-Type"] = "application/json";
  if (token) headers["Authorization"] = "Bearer " + token;

  let res: Response;
  try {
    res = await fetch(apiUrl + path, {
      method: init.method ?? "GET",
      headers,
      body: init.body === undefined ? undefined : JSON.stringify(init.body),
      signal: AbortSignal.timeout(init.timeoutMs ?? 20000),
    });
  } catch (err) {
    if (err instanceof DOMException && err.name === "TimeoutError") {
      throw new ApiError("timeout", "The API did not answer in time.");
    }
    throw new ApiError("unreachable", `Cannot reach the API at ${apiUrl}. Start it with: python api_server.py`);
  }

  if (res.ok) return (await res.json()) as T;

  let detail = "";
  try {
    const body = await res.json();
    detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail ?? "");
  } catch {
    // non-JSON error body
  }
  if (res.status === 401) {
    // The session expired or was ended elsewhere (signed out, password
    // changed, account disabled). Dropping it sends the app back to sign-in.
    if (token) session.end();
    throw new ApiError("unauthorized", detail || "Sign in to continue.");
  }
  if (res.status === 503) {
    throw new ApiError("loading", "The API is up but its model has not loaded yet.");
  }
  // Why a scan failed on the n8n side, in a sentence that says what to go and fix.
  if (detail && (res.status === 502 || res.status === 504)) {
    throw new ApiError("workflow", detail);
  }
  // Account errors (400/403/409/429), and the API's own 400s such as a refused
  // address, carry a sentence meant for the person.
  if (detail && res.status < 500 && (path.startsWith("/auth") || path.startsWith("/admin") || path.startsWith("/v1/inbox") || res.status === 400 || res.status === 403)) {
    throw new ApiError("http", detail);
  }
  throw new ApiError("http", `API returned HTTP ${res.status}${detail ? ": " + detail : ""}`);
}

// ── Endpoints ────────────────────────────────────────────────────────────────

export const api = {
  health: () => request<Health>("/health", { timeoutMs: 4000 }),
  classify: (text: string, emailId = "") =>
    request<Classification>("/v1/classify", { method: "POST", body: { text, explain: true, email_id: emailId } }),
  checkLink: (url: string) =>
    request<CheckResult>("/v1/check-link", { method: "POST", body: { url }, timeoutMs: 60000 }),
  checkImage: (imageUrl: string) =>
    request<CheckResult>("/v1/check-image", { method: "POST", body: { image_url: imageUrl }, timeoutMs: 60000 }),
  stats: (days = 30, recent = 50) => request<Stats>(`/v1/stats?days=${days}&recent=${recent}`),
  model: () => request<ModelInfo>("/v1/model"),
  keys: () => request<Record<string, ApiKeyRow>>("/v1/keys"),
  feedbackStats: () => request<FeedbackStats>("/feedback/stats"),
  feedbackHistory: () => request<RetrainRun[]>("/feedback/history"),
  sendFeedback: (text: string, correct: "SPAM" | "HAM", predicted: "SPAM" | "HAM", emailId: string, confidence: number) =>
    request<{ stored: boolean; was_wrong: boolean; retrain_due: boolean; retrain_reason: string }>("/feedback", {
      method: "POST",
      body: { text, correct_label: correct, predicted_label: predicted, email_id: emailId, confidence, source: "web" },
    }),
  retrain: (force: boolean) =>
    request<{ status: string; reason?: string; detail?: string }>(
      `/feedback/retrain?model_type=baseline&force=${force}`,
      { method: "POST" },
    ),

  // Website accounts (spam_detection/accounts.py)
  authConfig: () => request<{ has_users: boolean; signup_open: boolean }>("/auth/config", { timeoutMs: 4000 }),
  login: (email: string, password: string, remember: boolean) =>
    request<{ token: string; user: User }>("/auth/login", { method: "POST", body: { email, password, remember } }),
  register: (name: string, email: string, password: string) =>
    request<{ token: string; user: User }>("/auth/register", { method: "POST", body: { name, email, password } }),
  logout: () => request<{ ok: boolean }>("/auth/logout", { method: "POST" }),
  me: () => request<User>("/auth/me"),
  changePassword: (currentPassword: string, newPassword: string) =>
    request<User>("/auth/password", {
      method: "POST",
      body: { current_password: currentPassword, new_password: newPassword },
    }),
  users: () => request<User[]>("/admin/users"),
  createUser: (u: { name: string; email: string; password: string; role: User["role"] }) =>
    request<User>("/admin/users", { method: "POST", body: u }),
  updateUser: (id: number, change: { name?: string; role?: User["role"]; active?: boolean; password?: string; webhook_url?: string }) =>
    request<User>(`/admin/users/${id}`, { method: "PATCH", body: change }),
  deleteUser: (id: number) => request<{ deleted: number }>(`/admin/users/${id}`, { method: "DELETE" }),

  logs: (level?: string) => request<LogEvent[]>(`/admin/logs${level ? "?level=" + level : ""}`),
  notifications: () => request<Notification[]>("/admin/notifications"),

  // The signed-in account's inbox: its own connected Gmail, or else its copy
  // of the n8n workflow.
  inboxStatus: () => request<{ configured: boolean; n8n_up: boolean; gmail: GmailStatus }>("/v1/inbox/status", { timeoutMs: 6000 }),
  gmailStatus: () => request<GmailStatus>("/v1/gmail/status", { timeoutMs: 6000 }),
  /** The Google sign-in address; Google sends the browser back to returnTo. */
  gmailConnect: (returnTo: string) => request<{ url: string }>("/v1/gmail/connect", { method: "POST", body: { return_to: returnTo } }),
  gmailDisconnect: () => request<{ disconnected: string }>("/v1/gmail/disconnect", { method: "POST" }),
  // Fetching and classifying takes a while: ten emails ~15s through n8n, fifty
  // can take over a minute. The API gives up at 170s.
  scanInbox: (limit: number, filter: string) =>
    request<ScannedEmail[]>(`/v1/inbox/scan?limit=${limit}&filter=${encodeURIComponent(filter)}`, { timeoutMs: 180000 }),
};

/** Reachability only: this never runs the workflow. */
export async function isN8nUp(): Promise<boolean> {
  try {
    return (await api.inboxStatus()).n8n_up;
  } catch {
    return false;
  }
}

/** End the session on the server, then here. Signing out works even if the API is down. */
export async function signOut() {
  try {
    await api.logout();
  } catch {
    // Already expired, or the API is unreachable: the local session goes either way.
  }
  session.end();
}
