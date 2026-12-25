"use client";

import { useCallback, useEffect, useState } from "react";
import { usePathname, useSearchParams } from "next/navigation";
import { useAsync } from "@/hooks/useAsync";
import { forgetSearch, recallResult, rememberResult, rememberUrl } from "@/lib/searchMemory";

/**
 * Runs the search described by the page's URL. Submitting changes the URL, so reloading, sharing
 * and the Back button all work; a search already made in this tab is shown again as it was.
 * `load` must be a stable reference (declare it outside the component).
 */
export function useUrlSearch<T>(load: (params: URLSearchParams) => Promise<T>) {
  const pathname = usePathname();
  const params = useSearchParams();
  const query = params.toString();
  const url = query ? `${pathname}?${query}` : pathname;
  const [attempt, setAttempt] = useState(0);
  const remembered = query ? (recallResult(url) as T | undefined) : undefined;

  const run = useCallback(
    async (request: string) => {
      const target = request.slice(request.indexOf(" ") + 1);
      const result = await load(new URLSearchParams(target.slice(target.indexOf("?") + 1)));
      rememberResult(target, result);
      return result;
    },
    [load],
  );
  const { data, error } = useAsync(query && !remembered ? `${attempt} ${url}` : null, run);
  const result = remembered ?? data;

  useEffect(() => rememberUrl(pathname, url), [pathname, url]);

  const submit = (next: URLSearchParams) => {
    const target = `${pathname}?${next}`;
    forgetSearch(target);
    setAttempt((current) => current + 1);
    // Next.js keeps useSearchParams in step with the history API, without a trip to the server.
    if (target !== url) window.history.pushState(null, "", target);
  };

  return { params, url, attempt, result, error, isLoading: Boolean(query) && !result && !error, submit };
}
