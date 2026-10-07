import { createStore } from "./store";
import type { Verdict } from "./verdict";

/**
 * Analyses run from this browser. The API's own prediction log deliberately
 * holds no email text, so the subject lines shown in History can only come
 * from here; they never leave this browser.
 */
export interface HistoryEntry {
  id: string;
  ts: string;
  source: "Manual" | "Inbox" | "Link" | "Image";
  subject: string;
  from: string;
  verdict: Verdict | "Unknown";
  /** 0-100: spam probability, or a checker's risk score */
  risk: number;
  /** 0-100, or null when the source reports none (link and image checks) */
  confidence: number | null;
  ms: number | null;
}

const MAX_ENTRIES = 500;
const store = createStore<HistoryEntry[]>("cyberastryx.history", []);

let counter = 0;
function nextId(): string {
  counter += 1;
  return "EA-" + Date.now().toString(36).toUpperCase() + counter.toString(36).toUpperCase();
}

export const history = {
  use: store.use,
  get: store.get,
  add(entries: Omit<HistoryEntry, "id" | "ts">[], ts = new Date().toISOString()) {
    if (!entries.length) return;
    const stamped = entries.map((e) => ({ ...e, id: nextId(), ts }));
    store.update((current) => [...stamped, ...current].slice(0, MAX_ENTRIES));
  },
  clear: () => store.set([]),
};

// ── Export ───────────────────────────────────────────────────────────────────

function csvCell(value: unknown): string {
  const s = value === null || value === undefined ? "" : String(value);
  return /[",\n\r]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
}

export function toCsv(rows: Record<string, unknown>[], columns: string[]): string {
  return [columns.join(","), ...rows.map((r) => columns.map((c) => csvCell(r[c])).join(","))].join("\r\n");
}

export function download(filename: string, content: string, type = "text/plain") {
  const url = URL.createObjectURL(new Blob([content], { type: type + ";charset=utf-8" }));
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

// ── Formatting shared by the dashboards ──────────────────────────────────────

export function timeAgo(iso: string): string {
  const seconds = Math.max(0, (Date.now() - new Date(iso).getTime()) / 1000);
  if (seconds < 60) return "just now";
  if (seconds < 3600) return Math.floor(seconds / 60) + "m ago";
  if (seconds < 86400) return Math.floor(seconds / 3600) + "h ago";
  return Math.floor(seconds / 86400) + "d ago";
}

export function formatDateTime(iso: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  const pad = (n: number) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
}

export function pct(value: number | null | undefined, digits = 1): string {
  return value === null || value === undefined ? "—" : (value * 100).toFixed(digits) + "%";
}
