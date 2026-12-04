"use client";

import { useEffect } from "react";
import { usePathname, useRouter, useSearchParams } from "next/navigation";
import { formatTimestamp } from "@/lib/utils";

interface UrlPosition {
  videoName: string;
  frameIdx: string;
  timestamp: string;
}

/** Applies ?video_id=&frame_idx=&timestamp= once, then cleans the URL so reloads keep later edits. */
export function useUrlPosition(apply: (position: UrlPosition) => void) {
  const params = useSearchParams();
  const router = useRouter();
  const pathname = usePathname();

  useEffect(() => {
    const videoName = params.get("video_id");
    if (!videoName) return;
    apply({
      videoName,
      frameIdx: params.get("frame_idx") ?? "0",
      timestamp: formatTimestamp(params.get("timestamp")),
    });
    router.replace(pathname);
  }, [params, router, pathname, apply]);
}
