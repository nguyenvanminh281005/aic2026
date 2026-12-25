"use client";

import { useLayoutEffect } from "react";
import { recallScroll, rememberScroll } from "@/lib/searchMemory";

/** Puts every `data-scroll="<id>"` element back where it was for this search, and keeps track of it from there. */
export function useScrollMemory(url: string, ready: boolean) {
  useLayoutEffect(() => {
    if (!ready) return;
    for (const element of document.querySelectorAll<HTMLElement>("[data-scroll]")) {
      element.scrollTo(...recallScroll(url, element.dataset.scroll!));
    }
    const save = ({ target }: Event) => {
      if (target instanceof HTMLElement && target.dataset.scroll) {
        rememberScroll(url, target.dataset.scroll, [target.scrollLeft, target.scrollTop]);
      }
    };
    document.addEventListener("scroll", save, true); // scroll events do not bubble
    return () => document.removeEventListener("scroll", save, true);
  }, [url, ready]);
}
