"use client";

import { useState } from "react";
import { Check, Copy } from "lucide-react";
import FrameThumbnail from "@/components/frames/FrameThumbnail";
import Button from "@/components/ui/Button";
import Card from "@/components/ui/Card";
import VideoModal from "@/components/video/VideoModal";
import { useClipboard } from "@/hooks/useClipboard";
import { TrakeAnswer, TrakeFrame } from "@/types/trake";

const FALLBACK_FPS = 25;

export default function TrakeAnswerRow({ answer }: { answer: TrakeAnswer }) {
  const { copied, copy } = useClipboard();
  const [playing, setPlaying] = useState<TrakeFrame | null>(null);

  return (
    <Card className="p-3">
      <div className="mb-3 flex items-center gap-3">
        <span className="font-mono text-sm font-semibold text-primary">#{answer.rank}</span>
        <span className="font-mono text-sm font-semibold">{answer.video_id}</span>
        <span className="font-mono text-xs text-fg-muted">score {answer.score.toFixed(4)}</span>
        <Button variant="secondary" size="sm" onClick={() => copy(answer.csv_line)} className="ml-auto">
          {copied ? <Check className="size-4" aria-hidden="true" /> : <Copy className="size-4" aria-hidden="true" />}
          <span aria-live="polite">{copied ? "Đã chép" : "Chép CSV"}</span>
        </Button>
      </div>

      <ol className="grid grid-cols-[repeat(auto-fill,minmax(10rem,1fr))] gap-3">
        {answer.frames.map((frame) => (
          <li key={`${frame.event_index}-${frame.frame_idx}`} className="min-w-0">
            <div className="overflow-hidden rounded-lg">
              <FrameThumbnail
                src={frame.image_url}
                alt={`${answer.video_id}, sự kiện ${frame.event_index + 1}, frame ${frame.frame_idx}`}
                onPlay={() => setPlaying(frame)}
              />
            </div>
            <div className="mt-1 flex justify-between gap-2 text-xs">
              <span className="truncate text-fg-muted" title={frame.event}>
                {frame.event_index + 1}. {frame.event}
              </span>
              <span className="font-mono font-medium">{frame.frame_idx}</span>
            </div>
          </li>
        ))}
      </ol>

      {playing && (
        <VideoModal
          videoId={answer.video_id}
          frameIdx={playing.frame_idx}
          fps={playing.fps ?? FALLBACK_FPS}
          caption={`Sự kiện ${playing.event_index + 1}: ${playing.event}`}
          onClose={() => setPlaying(null)}
        />
      )}
    </Card>
  );
}
