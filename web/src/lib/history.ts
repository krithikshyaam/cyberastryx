import { createStore } from "./store";
import { session } from "./settings";
import type { Verdict } from "./verdict";

/**
 * Analyses run from this browser. The API's own prediction log deliberately
 * holds no email text, so the subject lines shown in History can only come
 * from here; they never leave this browser. Each account has its own list, so
 * someone signing in after you on the same browser does not see yours.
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

type HistoryStore = ReturnType<typeof createStore<HistoryEntry[]>>;
const stores = new Map<string, HistoryStore>();

function storeFor(user: { id: number; email: string } | undefined): HistoryStore {
  // The email is part of the key as well as the id: if users.db is ever
  // recreated, ids start again from 1 and must not inherit an old list.
  const key = user ? `cyberastryx.history.${user.id}.${user.email}` : "cyberastryx.history.signed-out";
  let store = stores.get(key);
  if (!store) {
    store = createStore<HistoryEntry[]>(key, []);
    stores.set(key, store);
  }
  return store;
}

const current = () => storeFor(session.get()?.user);

let counter = 0;
function nextId(): string {
  counter += 1;
  return "EA-" + Date.now().toString(36).toUpperCase() + counter.toString(36).toUpperCase();
}

export const history = {
  use: () => storeFor(session.use()?.user).use(),
  get: () => current().get(),
  add(entries: Omit<HistoryEntry, "id" | "ts">[], ts = new Date().toISOString()) {
    if (!entries.length) return;
    const stamped = entries.map((e) => ({ ...e, id: nextId(), ts }));
    current().update((list) => [...stamped, ...list].slice(0, MAX_ENTRIES));
  },
  clear: () => current().set([]),
};

// ── Export ───────────────────────────────────────────────────────────────────

function csvCell(value: unknown): string {
  let s = value === null || value === undefined ? "" : String(value);
  // Subjects and senders are written by whoever sent the email. A text cell
  // starting with = + - @ (or a tab or CR) is run as a formula by Excel and
  // other spreadsheets, so neutralise it with a leading apostrophe.
  if (typeof value === "string" && /^[=+\-@\t\r]/.test(s)) s = "'" + s;
  return /[",\n\r]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
}

export function toCsv(rows: Record<string, unknown>[], columns: string[]): string {
  return [columns.join(","), ...rows.map((r) => columns.map((c) => csvCell(r[c])).join(","))].join("\r\n");
}

export function download(filename: string, content: string, type = "text/plain") {
  // A byte-order mark lets Excel read a CSV as UTF-8; without it, subjects in
  // other scripts or with emoji come out garbled.
  const body = type === "text/csv" ? "﻿" + content : content;
  const url = URL.createObjectURL(new Blob([body], { type: type + ";charset=utf-8" }));
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  // Revoking at once can cancel the download in some browsers; give it a moment.
  setTimeout(() => URL.revokeObjectURL(url), 1000);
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
