"use client";

import { useRef, useEffect, useState, useCallback } from "react";
import { timestampToSeconds, formatTimestamp } from "@/lib/utils";
import { getVideoMetadata } from "@/lib/api/video";

const API_BASE_URL = process.env.NEXT_PUBLIC_BACKEND_URL || 'http://localhost:8000';

// Global cache for video FPS metadata
const fpsCache: Record<string, number> = {};

// Configure the seek step time in seconds (e.g. 0.5s)
const SEEK_STEP = 0.5;

export function extractFrameIdx(str: string | number | undefined | null): number | null {
  if (str === undefined || str === null) return null;
  if (typeof str === 'number') return isNaN(str) ? null : Math.floor(str);
  const s = String(str).trim();
  if (!s) return null;

  // Match trailing digits after _frame_, _shot_, _, or raw digits (e.g. L30_V083_frame_002173 -> 2173)
  const match = s.match(/(?:frame_|_shot_|_|\b)(\d{1,8})$/i);
  if (match && match[1]) {
    // Avoid matching video number like V001 from L30_V001
    if (s.endsWith('_V' + match[1]) || s.endsWith('V' + match[1])) return null;
    return parseInt(match[1], 10);
  }
  return null;
}

interface VideoPlayerProps {
  videoId: string;
  timestamp?: string | number;
  frameIdx?: number | string;
  shotId?: string;
  fps?: number;
  className?: string;
  onTimeUpdate?: (currentTime: number) => void;
  seekToTime?: number;
  autoPlay?: boolean;
}

export default function VideoPlayer({
  videoId,
  timestamp,
  frameIdx,
  shotId,
  fps: propFps,
  className = "",
  onTimeUpdate,
  seekToTime,
  autoPlay = false,
}: VideoPlayerProps) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const pendingSeekTimeRef = useRef<number | null>(null);
  const [videoFps, setVideoFps] = useState<number | null>(propFps || null);

  const cleanVideoId = String(videoId || "").trim().replace(/\.mp4$/i, "");

  // Extract frame index from props (frameIdx -> shotId -> timestamp)
  const targetFrameIdx = frameIdx !== undefined && frameIdx !== null
    ? (typeof frameIdx === 'number' ? frameIdx : extractFrameIdx(frameIdx))
    : extractFrameIdx(shotId) ?? extractFrameIdx(timestamp);

  // Suppress harmless browser media AbortErrors from triggering Next.js dev error overlay
  useEffect(() => {
    const handleUnhandledRejection = (e: PromiseRejectionEvent) => {
      if (
        e.reason?.name === 'AbortError' ||
        (typeof e.reason?.message === 'string' && e.reason.message.includes('aborted'))
      ) {
        e.preventDefault();
      }
    };
    window.addEventListener('unhandledrejection', handleUnhandledRejection);
    return () => {
      window.removeEventListener('unhandledrejection', handleUnhandledRejection);
    };
  }, []);

  // Fetch video metadata (fps) if not provided and frameIdx is present
  useEffect(() => {
    if (propFps) {
      setVideoFps(propFps);
      fpsCache[cleanVideoId] = propFps;
      return;
    }

    if (fpsCache[cleanVideoId]) {
      setVideoFps(fpsCache[cleanVideoId]);
      return;
    }

    if (cleanVideoId) {
      let isMounted = true;
      getVideoMetadata(cleanVideoId)
        .then((meta) => {
          if (isMounted && meta && meta.fps && meta.fps > 0) {
            fpsCache[cleanVideoId] = meta.fps;
            setVideoFps(meta.fps);
          }
        })
        .catch(() => {
          if (isMounted) setVideoFps(25.0);
        });

      return () => {
        isMounted = false;
      };
    }
  }, [cleanVideoId, propFps]);

  // Calculate target seek seconds
  let desiredSeconds: number;
  if (seekToTime !== undefined && seekToTime !== null) {
    desiredSeconds = typeof seekToTime === 'number' ? seekToTime : timestampToSeconds(seekToTime);
  } else if (targetFrameIdx !== null && targetFrameIdx !== undefined && targetFrameIdx >= 0) {
    const activeFps = videoFps || fpsCache[cleanVideoId] || (timestamp ? (targetFrameIdx / timestampToSeconds(timestamp)) : 25.0) || 25.0;
    desiredSeconds = targetFrameIdx / activeFps;
  } else {
    desiredSeconds = timestampToSeconds(timestamp);
  }

  // Safe seek function with queueing to prevent AbortError when seeking rapidly
  const performSeek = useCallback((targetTime: number) => {
    const video = videoRef.current;
    if (!video) return;

    if (video.readyState < 1) { // HAVE_NOTHING
      pendingSeekTimeRef.current = targetTime;
      return;
    }

    if (video.seeking) {
      pendingSeekTimeRef.current = targetTime;
      return;
    }

    try {
      const duration = video.duration;
      const clampedTime = duration && !isNaN(duration)
        ? Math.min(Math.max(0, targetTime), duration)
        : Math.max(0, targetTime);

      if (Math.abs(video.currentTime - clampedTime) > 0.04) {
        video.currentTime = clampedTime;
        console.log(`🎯 Seeked to ${clampedTime.toFixed(3)}s`);
      }

      if (autoPlay && video.paused) {
        const playPromise = video.play();
        if (playPromise !== undefined) {
          playPromise.catch((err) => {
            if (err.name !== 'AbortError' && err.name !== 'NotAllowedError') {
              console.warn('AutoPlay notice:', err);
            }
          });
        }
      }
    } catch (err) {
      console.warn("Seek error:", err);
    }
  }, [autoPlay]);

  // When desiredSeconds or videoFps changes
  useEffect(() => {
    const video = videoRef.current;
    if (!video) return;

    if (video.readyState >= 1) {
      performSeek(desiredSeconds);
    } else {
      pendingSeekTimeRef.current = desiredSeconds;
    }
  }, [desiredSeconds, videoFps, performSeek]);

  // Custom keyboard controls
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      const video = videoRef.current;
      if (!video) return;

      const target = e.target as HTMLElement;
      if (
        target.tagName === "INPUT" ||
        target.tagName === "TEXTAREA" ||
        target.isContentEditable
      ) {
        return;
      }

      switch (e.key) {
        case "ArrowLeft":
          e.preventDefault();
          video.currentTime = Math.max(0, video.currentTime - SEEK_STEP);
          break;
        case "ArrowRight":
          e.preventDefault();
          video.currentTime = Math.min(video.duration || Infinity, video.currentTime + SEEK_STEP);
          break;
        case " ":
          e.preventDefault();
          if (video.paused) {
            video.play().catch((err) => {
              if (err.name !== 'AbortError') console.error('Play error:', err);
            });
          } else {
            video.pause();
          }
          break;
      }
    };

    window.addEventListener("keydown", handleKeyDown);
    return () => {
      window.removeEventListener("keydown", handleKeyDown);
    };
  }, []);

  // Handle video time updates
  useEffect(() => {
    const video = videoRef.current;
    if (!video || !onTimeUpdate) return;

    const handleTimeUpdate = () => {
      onTimeUpdate(video.currentTime);
    };

    video.addEventListener("timeupdate", handleTimeUpdate);
    return () => {
      video.removeEventListener("timeupdate", handleTimeUpdate);
    };
  }, [onTimeUpdate, videoId]);

  // Clean up video on unmount
  useEffect(() => {
    const video = videoRef.current;
    return () => {
      if (video) {
        try {
          video.pause();
        } catch {
          // ignore
        }
      }
    };
  }, []);

  const handleVideoKeyDown = (e: React.KeyboardEvent<HTMLVideoElement>) => {
    const video = videoRef.current;
    if (!video) return;

    switch (e.key) {
      case "ArrowLeft":
        e.preventDefault();
        e.stopPropagation();
        video.currentTime = Math.max(0, video.currentTime - SEEK_STEP);
        break;
      case "ArrowRight":
        e.preventDefault();
        e.stopPropagation();
        video.currentTime = Math.min(video.duration || Infinity, video.currentTime + SEEK_STEP);
        break;
      case " ":
        e.preventDefault();
        e.stopPropagation();
        if (video.paused) {
          video.play().catch((err) => {
            if (err.name !== 'AbortError') console.error('Play error:', err);
          });
        } else {
          video.pause();
        }
        break;
    }
  };

  const handleLoadedMetadata = () => {
    const target = pendingSeekTimeRef.current !== null ? pendingSeekTimeRef.current : desiredSeconds;
    pendingSeekTimeRef.current = null;
    performSeek(target);
  };

  const handleCanPlay = () => {
    if (pendingSeekTimeRef.current !== null) {
      const target = pendingSeekTimeRef.current;
      pendingSeekTimeRef.current = null;
      performSeek(target);
    }
  };

  const handleSeeked = () => {
    if (pendingSeekTimeRef.current !== null) {
      const target = pendingSeekTimeRef.current;
      pendingSeekTimeRef.current = null;
      performSeek(target);
    }
  };

  if (!videoId) {
    return (
      <div className={`flex items-center justify-center bg-gray-900 text-gray-400 rounded-lg p-6 ${className}`}>
        <p className="text-sm">Không tìm thấy video ID</p>
      </div>
    );
  }

  const backendBase = (API_BASE_URL || 'http://localhost:8000').replace(/\/+$/, "");
  const videoUrl = `${backendBase}/videos/${cleanVideoId}.mp4`;

  return (
    <div className="relative w-full flex flex-col items-center">
      <video
        ref={videoRef}
        key={videoUrl}
        src={videoUrl}
        onKeyDown={handleVideoKeyDown}
        controls
        controlsList="nodownload"
        className={`rounded-lg ${className}`}
        preload="metadata"
        playsInline
        onLoadedMetadata={handleLoadedMetadata}
        onCanPlay={handleCanPlay}
        onSeeked={handleSeeked}
        onError={(e) => {
          const target = e.currentTarget;
          const err = target.error;
          // Ignore normal aborts (code 1) and empty source teardowns
          if (err && err.code !== 1 && target.src && target.src.includes('/videos/')) {
            console.warn(`Video load error (code ${err.code}):`, target.src);
          }
        }}
      >
        Trình duyệt không hỗ trợ video.
      </video>
      {targetFrameIdx !== null && targetFrameIdx !== undefined && (
        <div className="w-full mt-1.5 flex items-center justify-between text-xs text-gray-500 px-1">
          <span>Target Frame: <strong className="text-gray-800">#{targetFrameIdx}</strong></span>
          <span>Time: <strong className="text-gray-800">{desiredSeconds.toFixed(2)}s</strong> ({formatTimestamp(desiredSeconds)})</span>
          {videoFps && <span>FPS: <strong className="text-gray-800">{videoFps.toFixed(2)}</strong></span>}
        </div>
      )}
    </div>
  );
}




