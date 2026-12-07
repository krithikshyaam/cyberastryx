import type { Classification } from "./api";

export type Verdict = "Safe" | "Suspicious" | "Spam";
export type Risk = "Low" | "Medium" | "High" | "Critical";

// The bar the n8n workflow's "If" node applies before it labels anything as spam.
// Keep in sync with gmail_spam_detection_workflow.json, extension/content.js
// and spam_detection/evaluate_classifier_api.py.
export const MIN_CONFIDENCE = 0.85;
export const MIN_SPAM_PROB = 0.99;

/**
 * The model's raw label over-flags legitimate mail, so the pipeline only acts
 * on a stricter rule. This applies the same rule to a single classification:
 * "Spam" is what the pipeline would label as suspected spam, "Suspicious" is what the model
 * called spam but that falls short of the bar.
 */
export function verdictOf(r: Pick<Classification, "label" | "confidence" | "spam_prob">): Verdict {
  if (r.label !== "SPAM") return "Safe";
  return r.confidence >= MIN_CONFIDENCE && r.spam_prob >= MIN_SPAM_PROB ? "Spam" : "Suspicious";
}

/** Verdict strings coming back from n8n or the link/image checker. */
export function normaliseVerdict(raw: string | undefined): Verdict | "Unknown" {
  const v = (raw ?? "").toUpperCase();
  if (v === "SPAM" || v.includes("PHISH")) return "Spam";
  if (v === "SUSPICIOUS") return "Suspicious";
  if (v === "CLEAN" || v === "HAM" || v === "SAFE") return "Safe";
  return "Unknown";
}

/** risk is 0-100: the spam probability, or a checker's risk score. */
export function riskLevel(risk: number): Risk {
  if (risk >= 99) return "Critical";
  if (risk >= 85) return "High";
  if (risk >= 50) return "Medium";
  return "Low";
}

export const VERDICT_STYLE: Record<Verdict | "Unknown", { text: string; badge: string; fill: string }> = {
  Safe: { text: "text-emerald-400", badge: "text-emerald-400 bg-emerald-500/10 border-emerald-500/20", fill: "#10b981" },
  Suspicious: { text: "text-yellow-400", badge: "text-yellow-400 bg-yellow-500/10 border-yellow-500/20", fill: "#eab308" },
  Spam: { text: "text-red-400", badge: "text-red-400 bg-red-500/10 border-red-500/20", fill: "#ef4444" },
  Unknown: { text: "text-neutral-400", badge: "text-neutral-400 bg-neutral-500/10 border-neutral-500/20", fill: "#737373" },
};
