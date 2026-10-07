import { settings } from "./settings";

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
  metrics?: { accuracy: number; f1: number; precision: number; recall: number; auc: number };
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
  verdict: string;
  confidence: number;
  risk: number;
  date: string;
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
  const { apiUrl, apiKey } = settings.get();
  const headers: Record<string, string> = {};
  if (init.body !== undefined) headers["Content-Type"] = "application/json";
  if (apiKey) headers["Authorization"] = "Bearer " + apiKey;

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

  if (res.status === 401) {
    throw new ApiError(
      "unauthorized",
      apiKey
        ? "The API rejected the key. Check it in Settings."
        : "The API needs a key. Paste one from generate_key.py into Settings.",
    );
  }
  if (res.status === 503) {
    throw new ApiError("loading", "The API is up but its model has not loaded yet.");
  }
  if (!res.ok) {
    let detail = "";
    try {
      const body = await res.json();
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail ?? "");
    } catch {
      // non-JSON error body
    }
    throw new ApiError("http", `API returned HTTP ${res.status}${detail ? ": " + detail : ""}`);
  }
  return (await res.json()) as T;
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
};

// ── Inbox scan (through n8n) ─────────────────────────────────────────────────

// n8n fetches from Gmail and classifies every email before it answers; ten
// take ~15s, fifty can take over a minute.
const SCAN_TIMEOUT_MS = 180000;

function n8nOrigin(webhookUrl: string): string | null {
  try {
    return new URL(webhookUrl).origin;
  } catch {
    return null;
  }
}

/**
 * Reachability only. This must never GET the webhook itself: that runs the
 * whole workflow (Gmail fetch + classification) every time it is called.
 */
export async function isN8nUp(): Promise<boolean> {
  const origin = n8nOrigin(settings.get().webhookUrl);
  if (!origin) return false;
  try {
    // no-cors: the response is opaque, but the promise only rejects when
    // nothing answers, which is all this needs to know.
    await fetch(origin + "/healthz", { mode: "no-cors", signal: AbortSignal.timeout(3000) });
    return true;
  } catch {
    return false;
  }
}

export async function scanInbox(limit: number, filter: string): Promise<ScannedEmail[]> {
  const { webhookUrl } = settings.get();
  let res: Response;
  try {
    res = await fetch(`${webhookUrl}?limit=${encodeURIComponent(limit)}&filter=${encodeURIComponent(filter)}`, {
      signal: AbortSignal.timeout(SCAN_TIMEOUT_MS),
    });
  } catch (err) {
    // A browser reports every network-level failure (refused, CORS, an
    // unregistered webhook) as the same bare "Failed to fetch", so probe to
    // find out which it was.
    if (err instanceof DOMException && err.name === "TimeoutError") {
      throw new ApiError("timeout", `The scan took longer than ${SCAN_TIMEOUT_MS / 1000}s. Try fewer emails.`);
    }
    if (!(await isN8nUp())) {
      throw new ApiError("unreachable", "Cannot reach n8n. Start it, then scan again.");
    }
    throw new ApiError(
      "workflow",
      "n8n is running but the scan webhook did not answer. In n8n, open “Gmail Spam Detection” and click " +
        "Publish: the webhook only exists while the workflow is published.",
    );
  }
  if (!res.ok) {
    throw new ApiError("http", `n8n returned HTTP ${res.status}. Open n8n → Executions to see which node failed.`);
  }

  const raw = await res.text();
  if (!raw.trim()) {
    // n8n answers with an empty 200 when a node in the workflow fails.
    let apiOk = false;
    try {
      apiOk = (await api.health()).status === "ok";
    } catch {
      apiOk = false;
    }
    throw new ApiError(
      "workflow",
      apiOk
        ? "The n8n workflow failed partway through. Open n8n → Executions to see which node failed."
        : "The workflow failed at “Classify Email” because the Cyberastryx API is not running. Start it with: python api_server.py",
    );
  }

  let data: unknown;
  try {
    data = JSON.parse(raw);
  } catch {
    throw new ApiError("workflow", "n8n returned something that is not JSON: " + raw.slice(0, 120));
  }
  if (Array.isArray(data)) return data as ScannedEmail[];
  const wrapped = data as { emails?: ScannedEmail[]; results?: ScannedEmail[] };
  return wrapped.emails ?? wrapped.results ?? [];
}
