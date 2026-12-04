"use client";

import { useMemo, useState } from "react";
import VideoModal from "@/components/video/VideoModal";
import { FrameResult } from "@/types/search";
import FrameCard from "./FrameCard";

/** Groups frames by video; videos and their frames are ordered by best score. */
function groupByVideo(frames: FrameResult[]) {
  const groups = new Map<string, FrameResult[]>();
  for (const frame of [...frames].sort((a, b) => (b.score ?? 0) - (a.score ?? 0))) {
    const group = groups.get(frame.video_id);
    if (group) group.push(frame);
    else groups.set(frame.video_id, [frame]);
  }
  return [...groups];
}

export default function FrameResults({ frames }: { frames: FrameResult[] }) {
  const [playing, setPlaying] = useState<FrameResult | null>(null);
  const groups = useMemo(() => groupByVideo(frames), [frames]);

  return (
    <div className="space-y-6">
      <p role="status" className="text-sm text-fg-muted">
        <strong className="text-fg">{frames.length}</strong> frame từ{" "}
        <strong className="text-fg">{groups.length}</strong> video
      </p>

      {groups.map(([videoId, videoFrames], groupIndex) => (
        <section key={videoId} aria-labelledby={`video-${videoId}`}>
          <div className="mb-2 flex items-baseline gap-2">
            <h2 id={`video-${videoId}`} className="font-mono text-sm font-semibold">
              {videoId}
            </h2>
            <span className="text-xs text-fg-muted">{videoFrames.length} frame</span>
          </div>
          <ul className="flex gap-3 overflow-x-auto pb-2">
            {videoFrames.map((frame, index) => (
              <li key={frame.frame_id} className="w-52 shrink-0">
                <FrameCard
                  frame={frame}
                  badge={groupIndex === 0 && index === 0 ? "Top 1" : undefined}
                  onPlay={setPlaying}
                />
              </li>
            ))}
          </ul>
        </section>
      ))}

      {playing && (
        <VideoModal
          videoId={playing.video_id}
          frameIdx={playing.frame_idx}
          fps={playing.fps}
          onClose={() => setPlaying(null)}
        />
      )}
    </div>
  );
}
