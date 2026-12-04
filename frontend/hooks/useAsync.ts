"use client";

import { useEffect, useState } from "react";
import { toErrorMessage } from "@/lib/api";

interface State<T> {
  key: string;
  data: T | null;
  error: string | null;
}

/** Loads data whenever `key` changes; a null key disables loading. */
export function useAsync<T>(key: string | null, load: (key: string) => Promise<T>) {
  const [state, setState] = useState<State<T> | null>(null);

  useEffect(() => {
    if (key === null) return;
    let active = true;
    load(key)
      .then((data) => active && setState({ key, data, error: null }))
      .catch((error) => active && setState({ key, data: null, error: toErrorMessage(error) }));
    return () => {
      active = false;
    };
  }, [key, load]);

  const current = key !== null && state?.key === key ? state : null;
  return { data: current?.data ?? null, error: current?.error ?? null, isLoading: key !== null && !current };
}
