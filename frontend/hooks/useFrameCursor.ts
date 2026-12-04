"use client";

import { useState } from "react";
import { formatTimestamp, timestampToSeconds } from "@/lib/utils";

export interface FramePosition {
  frameIdx: string;
  timestamp: string;
}

export interface SeekRequest {
  seconds: number;
  id: number;
}

interface FrameCursorOptions {
  /** Changes whenever the player should jump to the position's frame (new video or file). */
  cursorKey: string;
  position: FramePosition;
  fps?: number;
  onChange: (position: FramePosition) => void;
}

/** Keeps a frame index, a timestamp and the video player in sync. */
export function useFrameCursor({ cursorKey, position, fps, onChange }: FrameCursorOptions) {
  const [seek, setSeek] = useState<(SeekRequest & { cursorKey: string }) | null>(null);

  // Aim at the middle of the frame so rounding never lands on the previous one.
  const secondsOfFrame = (frame: number) => (fps ? (frame + 0.5) / fps : 0);

  const seekTo = (seconds: number) =>
    setSeek((current) => ({ cursorKey, seconds, id: (current?.id ?? 0) + 1 }));

  if (fps && seek?.cursorKey !== cursorKey) {
    seekTo(secondsOfFrame(parseInt(position.frameIdx, 10) || 0));
  }

  const setFrame = (frameIdx: string) => {
    const frame = parseInt(frameIdx, 10);
    if (!fps || Number.isNaN(frame) || frame < 0) {
      onChange({ ...position, frameIdx });
      return;
    }
    onChange({ frameIdx, timestamp: formatTimestamp(frame / fps) });
    seekTo(secondsOfFrame(frame));
  };

  const setTimestamp = (timestamp: string) => {
    if (!fps) {
      onChange({ ...position, timestamp });
      return;
    }
    const seconds = timestampToSeconds(timestamp);
    onChange({ timestamp, frameIdx: String(Math.floor(seconds * fps)) });
    seekTo(seconds);
  };

  const stepFrame = (delta: number) => setFrame(String(Math.max(0, (parseInt(position.frameIdx, 10) || 0) + delta)));

  const stepSeconds = (delta: number) => {
    if (fps) stepFrame(Math.round(delta * fps));
  };

  /** Called by the player while the user plays or scrubs the video. */
  const onPlayerTime = (seconds: number) => {
    if (!fps || (seek && Math.abs(seconds - seek.seconds) < 0.05)) return;
    onChange({ frameIdx: String(Math.floor(seconds * fps)), timestamp: formatTimestamp(seconds) });
  };

  return { seek, setFrame, setTimestamp, stepFrame, stepSeconds, onPlayerTime };
}
