"use client";

import { useCallback, useSyncExternalStore } from "react";

const values = new Map<string, unknown>();
const listeners = new Set<() => void>();

function read<T>(key: string, fallback: T): T {
  if (!values.has(key)) {
    let value: unknown = fallback;
    try {
      const raw = localStorage.getItem(key);
      if (raw) value = JSON.parse(raw);
    } catch {
      // Unreadable or corrupted storage: start from the fallback.
    }
    values.set(key, value);
  }
  return values.get(key) as T;
}

function subscribe(listener: () => void) {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

/**
 * useState persisted in localStorage. The server and first client render use
 * `fallback`, which must be a stable reference (declare it outside the component).
 */
export function useStoredState<T>(key: string, fallback: T) {
  const value = useSyncExternalStore(
    subscribe,
    () => read(key, fallback),
    () => fallback,
  );

  const setValue = useCallback(
    (update: T | ((current: T) => T)) => {
      const current = read(key, fallback);
      const next = typeof update === "function" ? (update as (c: T) => T)(current) : update;
      values.set(key, next);
      try {
        localStorage.setItem(key, JSON.stringify(next));
      } catch {
        // Storage full or disabled: keep the value in memory only.
      }
      listeners.forEach((listener) => listener());
    },
    [key, fallback],
  );

  return [value, setValue] as const;
}
