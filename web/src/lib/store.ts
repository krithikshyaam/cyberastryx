import { useSyncExternalStore } from "react";

/**
 * A value kept in localStorage and shared by every component that reads it.
 * Everything the site remembers lives in this browser only: connection
 * settings, the signed-in session, and the analysis history.
 */
export function createStore<T>(key: string, fallback: T) {
  const listeners = new Set<() => void>();
  let cached: T | undefined;

  function read(): T {
    if (cached !== undefined) return cached;
    try {
      const raw = localStorage.getItem(key);
      cached = raw === null ? fallback : (JSON.parse(raw) as T);
    } catch {
      cached = fallback;
    }
    return cached as T;
  }

  function write(value: T) {
    cached = value;
    try {
      localStorage.setItem(key, JSON.stringify(value));
    } catch {
      // Storage full or blocked: keep working from memory for this session.
    }
    listeners.forEach((l) => l());
  }

  function subscribe(listener: () => void) {
    listeners.add(listener);
    return () => {
      listeners.delete(listener);
    };
  }

  return {
    get: read,
    set: write,
    update: (fn: (current: T) => T) => write(fn(read())),
    use: () => useSyncExternalStore(subscribe, read, read),
  };
}
