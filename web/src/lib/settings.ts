import { createStore } from "./store";

export interface Settings {
  /** Base URL of spam_detection/api_server.py */
  apiUrl: string;
  /** An sk-spam-... key from generate_key.py. Empty works while the server has no keys. */
  apiKey: string;
  /** Production webhook of the "Gmail Spam Detection" n8n workflow */
  webhookUrl: string;
}

export const DEFAULT_SETTINGS: Settings = {
  apiUrl: "http://127.0.0.1:8000",
  apiKey: "",
  webhookUrl: "http://localhost:5678/webhook/cyberastryx-scan",
};

const store = createStore<Settings>("cyberastryx.settings", DEFAULT_SETTINGS);

export const settings = {
  get: (): Settings => ({ ...DEFAULT_SETTINGS, ...store.get() }),
  set: (next: Settings) =>
    store.set({
      apiUrl: next.apiUrl.trim().replace(/\/+$/, "") || DEFAULT_SETTINGS.apiUrl,
      apiKey: next.apiKey.trim(),
      webhookUrl: next.webhookUrl.trim() || DEFAULT_SETTINGS.webhookUrl,
    }),
  use: (): Settings => ({ ...DEFAULT_SETTINGS, ...store.use() }),
};

// ── Demo session ─────────────────────────────────────────────────────────────
// Sign-in is not connected to an account system: there is no backend that
// stores users. The session only remembers what was typed, so the dashboard
// can greet you and survive a refresh.

export interface Session {
  name: string;
  email: string;
  role: "user" | "admin";
  since: string;
}

const sessionStore = createStore<Session | null>("cyberastryx.session", null);

export const session = {
  get: sessionStore.get,
  use: sessionStore.use,
  start(name: string, email: string, role: "user" | "admin") {
    const previous = sessionStore.get();
    sessionStore.set({
      name: name.trim() || email.split("@")[0] || "Local user",
      email: email.trim(),
      role,
      since: previous?.since ?? new Date().toISOString(),
    });
  },
  end: () => sessionStore.set(null),
};

export function initials(name: string): string {
  const parts = name.trim().split(/\s+/).filter(Boolean);
  if (!parts.length) return "?";
  return (parts[0][0] + (parts.length > 1 ? parts[parts.length - 1][0] : "")).toUpperCase();
}
