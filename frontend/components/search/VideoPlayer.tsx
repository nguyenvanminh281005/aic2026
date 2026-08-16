"use client";

import { useRef, useEffect } from "react";
const API_BASE_URL = process.env.NEXT_PUBLIC_BACKEND_URL || 'http://localhost:8000';

// Configure the seek step time in seconds (e.g. 0.5s)
const SEEK_STEP = 0.5;

interface VideoPlayerProps {
  videoId: string;
  timestamp: string | number;
  className?: string;
  onTimeUpdate?: (currentTime: number) => void; // Callback when video time changes
  seekToTime?: number; // Explicit time to seek to (in seconds)
}

export default function VideoPlayer({
  videoId,
  timestamp,
  className = "",
  onTimeUpdate,
  seekToTime,
}: VideoPlayerProps) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const lastSeekTimeRef = useRef<number | null>(null); // Track last seek to prevent loops

  const timestampToSeconds = (ts: string | number): number => {
    // If already a number, return it directly
    if (typeof ts === 'number') {
      return ts;
    }
    
    // If string, parse it
    const parts = ts.split(":");
    const hours = parseInt(parts[0] || "0");
    const minutes = parseInt(parts[1] || "0");
    const seconds = parseFloat(parts[2] || "0");
    return hours * 3600 + minutes * 60 + seconds;
  };

  // Handle explicit seek requests from parent component
  useEffect(() => {
    const video = videoRef.current;
    if (!video || seekToTime === undefined || seekToTime === null) return;
    
    // Only seek if the time is different from last seek (prevent unnecessary seeks)
    if (lastSeekTimeRef.current === seekToTime) return;
    
    lastSeekTimeRef.current = seekToTime;
    video.currentTime = seekToTime;
  }, [seekToTime]);

  // Custom keyboard controls
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      const video = videoRef.current;
      if (!video) return;
      
      // Ignore if typing in input/textarea/contenteditable
      const target = e.target as HTMLElement;
      if (
        target.tagName === "INPUT" ||
        target.tagName === "TEXTAREA" ||
        target.isContentEditable
      ) {
        return;
      }
      
      switch(e.key) {
        case "ArrowLeft":
          e.preventDefault();
          video.currentTime = Math.max(0, video.currentTime - SEEK_STEP);
          break;
        case "ArrowRight":
          e.preventDefault();
          video.currentTime = Math.min(video.duration, video.currentTime + SEEK_STEP);
          break;
        case " ": // Space bar
          e.preventDefault();
          if (video.paused) {
            video.play().catch(err => {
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

  // Clean up video connection on unmount to prevent browser connection exhaustion
  useEffect(() => {
    return () => {
      const video = videoRef.current;
      if (video) {
        // Clear src and force load to instantly abort any ongoing network requests
        video.removeAttribute('src');
        video.load();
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
        video.currentTime = Math.min(video.duration, video.currentTime + SEEK_STEP);
        break;
      case " ": // Space bar
        e.preventDefault();
        e.stopPropagation();
        if (video.paused) {
          video.play().catch(err => {
            if (err.name !== 'AbortError') console.error('Play error:', err);
          });
        } else {
          video.pause();
        }
        break;
    }
  };

  const videoUrl = `${API_BASE_URL}/videos/${videoId}.mp4`;

  return (
    <video
      ref={videoRef}
      src={videoUrl}
      onKeyDown={handleVideoKeyDown}
      controls
      controlsList="nodownload"
      className={`rounded-lg ${className}`}
      preload="metadata"
      style={{
        // Force controls to always show
        /* @ts-ignore */
        '--video-controls-display': 'flex'
      }}
      onError={(e) => {
        // Suppress the AbortError overlay in Next.js when src changes rapidly
        console.warn("Video load aborted or error:", e);
      }}
      onLoadedMetadata={(e) => {
        // Force controls to be visible
        const video = e.currentTarget;
        video.setAttribute('controls', 'true');
        
        // Auto-seek to timestamp when video is ready
        const targetTime = timestampToSeconds(timestamp);
        video.currentTime = targetTime;
        console.log(`🎯 Video loaded, seeking to ${targetTime}s (${timestamp})`);
      }}
    >
      Trình duyệt không hỗ trợ video.
    </video>
  );
}
