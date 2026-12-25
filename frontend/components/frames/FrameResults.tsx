"use client";

import { useMemo, useState } from "react";
import VideoModal from "@/components/video/VideoModal";
import { useStoredState } from "@/hooks/useStoredState";
import { formatTimestamp } from "@/lib/utils";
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

/** Keep the strongest match in a neighborhood, without removing any results from the index. */
function spacedFrames(frames: FrameResult[]) {
  const kept: FrameResult[] = [];
  for (const frame of frames) {
    if (kept.every((other) => Math.abs(other.timestamp - frame.timestamp) >= 10)) kept.push(frame);
  }
  return kept;
}

function MatchTimeline({ frames, onPlay }: { frames: FrameResult[]; onPlay: (frame: FrameResult) => void }) {
  const duration = frames[0].video_duration;
  if (!duration || frames.length < 2) return null;
  const end = Math.max(duration, ...frames.map((frame) => frame.timestamp));
  return (
    <div className="mb-1 flex items-center gap-3 text-xs text-fg-muted">
      <button
        type="button"
        className="relative h-7 flex-1 cursor-pointer"
        title="Bấm để phát từ kết quả gần nhất"
        aria-label={`Phát từ kết quả tốt nhất tại ${formatTimestamp(frames[0].timestamp)}`}
        onClick={(event) => {
          if (!event.detail) return onPlay(frames[0]);
          const rect = event.currentTarget.getBoundingClientRect();
          const time = ((event.clientX - rect.left) / rect.width) * end;
          const distance = (frame: FrameResult) => Math.abs(frame.timestamp - time);
          onPlay(frames.reduce((best, frame) => (distance(frame) < distance(best) ? frame : best)));
        }}
      >
        <span className="absolute inset-x-0 top-1/2 h-1 -translate-y-1/2 rounded-full bg-line" />
        {frames.map((frame) => (
          <span
            key={frame.frame_id}
            className="absolute top-1/2 h-3 w-1 -translate-x-1/2 -translate-y-1/2 rounded-full bg-primary"
            style={{ left: `${(frame.timestamp / end) * 100}%` }}
            title={formatTimestamp(frame.timestamp)}
          />
        ))}
      </button>
      <span className="font-mono">{formatTimestamp(end)}</span>
    </div>
  );
}

export default function FrameResults({ frames }: { frames: FrameResult[] }) {
  const [playing, setPlaying] = useState<FrameResult | null>(null);
  const [compact, setCompact] = useStoredState("compact_results", false);
  const groups = useMemo(() => groupByVideo(frames).map(([id, all]) => ({
    id, all, spaced: spacedFrames(all),
  })), [frames]);
  const compactCount = groups.reduce((count, group) => count + group.spaced.length, 0);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-2 text-sm">
        <p role="status" className="text-fg-muted">
          <strong className="text-fg">{compact ? compactCount : frames.length}</strong> frame từ{" "}
          <strong className="text-fg">{groups.length}</strong> video
        </p>
        {compactCount < frames.length && (
          <label className="flex cursor-pointer items-center gap-2">
            <input type="checkbox" className="accent-primary" checked={compact} onChange={(e) => setCompact(e.target.checked)} />
            Gộp các frame cách nhau dưới 10 giây
          </label>
        )}
      </div>

      {groups.map(({ id, all, spaced }, groupIndex) => {
        const videoFrames = compact ? spaced : all;
        const label = all[0].video_label;
        return (
          <section key={id} aria-label={label || id}>
            <div className="mb-1 flex flex-wrap items-baseline gap-x-3 gap-y-1">
              <h2 className="text-sm font-semibold [overflow-wrap:anywhere]">{label || id}</h2>
              {label && <span className="font-mono text-xs text-fg-muted">{id}</span>}
              <span className="text-xs text-fg-muted">{videoFrames.length} frame</span>
            </div>
            <MatchTimeline frames={videoFrames} onPlay={setPlaying} />
            <ul data-scroll={`row-${id}`} className="flex gap-3 overflow-x-auto pb-2">
              {videoFrames.map((frame, index) => (
                <li key={frame.frame_id} className="w-52 shrink-0">
                  <FrameCard
                    frame={frame}
                    showScore={false}
                    badge={groupIndex === 0 && index === 0 ? "Top 1" : undefined}
                    onPlay={setPlaying}
                  />
                </li>
              ))}
            </ul>
          </section>
        );
      })}
      {playing && (
        <VideoModal
          videoId={playing.video_id}
          frameIdx={playing.frame_idx}
          fps={playing.fps}
          startSeconds={playing.play_from}
          onClose={() => setPlaying(null)}
        />
      )}
    </div>
  );
}
