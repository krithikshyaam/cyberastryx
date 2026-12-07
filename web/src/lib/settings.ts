import { createStore } from "./store";

export interface Settings {
  /** Base URL of spam_detection/api_server.py */
  apiUrl: string;
}

export const DEFAULT_SETTINGS: Settings = {
  apiUrl: "http://127.0.0.1:8000",
};

const store = createStore<Settings>("cyberastryx.settings", DEFAULT_SETTINGS);

function pick(s: Partial<Settings>): Settings {
  // Older versions also stored an API key and a webhook address here. The site
  // now signs in, and the API holds each account's webhook.
  return { apiUrl: s.apiUrl ?? DEFAULT_SETTINGS.apiUrl };
}

export const settings = {
  get: (): Settings => pick(store.get()),
  set: (next: Settings) =>
    store.set({
      apiUrl: next.apiUrl.trim().replace(/\/+$/, "") || DEFAULT_SETTINGS.apiUrl,
    }),
  use: (): Settings => pick(store.use()),
};

// ── Session ──────────────────────────────────────────────────────────────────
// A signed-in website account (spam_detection/accounts.py). The token is sent
// as "Authorization: Bearer ..." on every API call; the API decides what the
// account may do, so the role kept here only chooses which dashboard to show.

export interface User {
  id: number;
  email: string;
  name: string;
  role: "user" | "admin";
  active: boolean;
  created_at: string;
  last_login: string | null;
  /** This account's copy of the n8n workflow; null until an admin connects it. */
  webhook_url: string | null;
}

export interface Session {
  token: string;
  user: User;
}

const sessionStore = createStore<Session | null>("cyberastryx.session", null);

function valid(s: Session | null): Session | null {
  // Sessions saved by the old demo sign-in have no token; treat them as signed out.
  return s && typeof s.token === "string" && s.user ? s : null;
}

export const session = {
  get: () => valid(sessionStore.get()),
  use: () => valid(sessionStore.use()),
  start: (token: string, user: User) => sessionStore.set({ token, user }),
  setUser: (user: User) => {
    const current = valid(sessionStore.get());
    if (current) sessionStore.set({ ...current, user });
  },
  end: () => sessionStore.set(null),
};

export function initials(name: string): string {
  const parts = name.trim().split(/\s+/).filter(Boolean);
  if (!parts.length) return "?";
  return (parts[0][0] + (parts.length > 1 ? parts[parts.length - 1][0] : "")).toUpperCase();
}
