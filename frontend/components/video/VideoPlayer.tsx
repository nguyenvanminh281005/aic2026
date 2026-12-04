"use client";

import { useCallback, useEffect, useRef } from "react";
import type { SeekRequest } from "@/hooks/useFrameCursor";
import { videoStreamUrl } from "@/lib/api";

const SEEK_STEP_SECONDS = 0.5;
/** Keys pressed on these elements keep their native behaviour. */
const TEXT_TARGETS = "input, textarea, select, [contenteditable]";
const SPACE_TARGETS = `${TEXT_TARGETS}, button, a, summary`;

interface VideoPlayerProps {
  videoId: string;
  startSeconds?: number;
  /** Controlled seeking; overrides startSeconds. */
  seek?: SeekRequest | null;
  onTimeUpdate?: (seconds: number) => void;
  autoPlay?: boolean;
}

export default function VideoPlayer({ videoId, startSeconds = 0, seek, onTimeUpdate, autoPlay }: VideoPlayerProps) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const targetRef = useRef(0);
  const target = seek ? seek.seconds : startSeconds;

  const applyTarget = useCallback(() => {
    const video = videoRef.current;
    if (!video || video.readyState < HTMLMediaElement.HAVE_METADATA) return;
    video.currentTime = Math.min(targetRef.current, video.duration || targetRef.current);
  }, []);

  useEffect(() => {
    targetRef.current = target;
    applyTarget();
  }, [target, seek?.id, applyTarget]);

  useEffect(() => {
    const handleKeyDown = (event: KeyboardEvent) => {
      const video = videoRef.current;
      const native = event.key === " " ? SPACE_TARGETS : TEXT_TARGETS;
      if (!video || (event.target as HTMLElement).closest?.(native)) return;

      if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
        const direction = event.key === "ArrowLeft" ? -1 : 1;
        video.currentTime = Math.max(0, video.currentTime + direction * SEEK_STEP_SECONDS);
      } else if (event.key === " ") {
        if (video.paused) video.play().catch(() => {});
        else video.pause();
      } else {
        return;
      }
      event.preventDefault();
    };

    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, []);

  return (
    <div className="w-full">
      <video
        ref={videoRef}
        key={videoId}
        src={videoStreamUrl(videoId)}
        controls
        controlsList="nodownload"
        preload="metadata"
        playsInline
        autoPlay={autoPlay}
        onLoadedMetadata={applyTarget}
        onTimeUpdate={(event) => onTimeUpdate?.(event.currentTarget.currentTime)}
        className="aspect-video max-h-[60dvh] w-full rounded-lg bg-black"
      >
        Trình duyệt không hỗ trợ video.
      </video>
      <p className="mt-1 text-xs text-fg-muted">Phím Space để phát/dừng, ← → để tua {SEEK_STEP_SECONDS} giây.</p>
    </div>
  );
}
