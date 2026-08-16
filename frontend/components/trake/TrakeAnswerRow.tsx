'use client';

/* eslint-disable @next/next/no-img-element */

import { useState } from 'react';
import { Check, Copy, Play } from 'lucide-react';
import Modal from '@/components/ui/Modal';
import VideoPlayer from '@/components/search/VideoPlayer';
import { getFullImageUrl } from '@/lib/api';
import { formatTimestamp } from '@/lib/utils';
import { TrakeAnswer, TrakeFrame } from '@/types/trake';


interface TrakeAnswerRowProps {
  answer: TrakeAnswer;
}


export default function TrakeAnswerRow({ answer }: TrakeAnswerRowProps) {
  const [copied, setCopied] = useState(false);
  const [selectedFrame, setSelectedFrame] = useState<TrakeFrame | null>(null);

  const copyAnswer = async () => {
    await navigator.clipboard.writeText(answer.csv_line);
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1200);
  };

  return (
    <article className="border-b border-gray-200 py-4 last:border-b-0">
      <div className="mb-3 flex flex-wrap items-center gap-x-3 gap-y-2">
        <span className="w-9 font-mono text-sm font-semibold text-gray-500">
          #{answer.rank}
        </span>
        <span className="text-sm font-semibold text-gray-950">{answer.video_id}</span>
        <span className="text-xs tabular-nums text-gray-500">
          score {answer.score.toFixed(4)}
        </span>
        <button
          type="button"
          onClick={copyAnswer}
          title="Copy CSV line"
          className="ml-auto flex h-8 w-8 items-center justify-center rounded-md border border-gray-300 text-gray-600 hover:bg-gray-100 hover:text-gray-950"
        >
          {copied ? <Check className="h-4 w-4" /> : <Copy className="h-4 w-4" />}
        </button>
      </div>

      <div
        className="grid gap-3"
        style={{ gridTemplateColumns: 'repeat(auto-fit, minmax(150px, 1fr))' }}
      >
        {answer.frames.map((frame) => (
          <div key={`${frame.event_index}-${frame.frame_idx}`} className="min-w-0">
            <button
              type="button"
              onClick={() => setSelectedFrame(frame)}
              className="group relative block aspect-video w-full overflow-hidden rounded-md bg-gray-200 text-left"
              title={`Play ${answer.video_id} at frame ${frame.frame_idx}`}
            >
              <img
                src={getFullImageUrl(frame.image_url)}
                alt={`${answer.video_id}, event ${frame.event_index + 1}, frame ${frame.frame_idx}`}
                className="h-full w-full object-cover"
                loading="lazy"
              />
              <span className="absolute inset-0 flex items-center justify-center bg-black/0 transition-colors group-hover:bg-black/25">
                <Play className="h-6 w-6 text-white opacity-0 transition-opacity group-hover:opacity-100" />
              </span>
            </button>
            <div className="mt-1 flex items-center justify-between gap-2 text-xs">
              <span className="truncate text-gray-600" title={frame.event}>
                E{frame.event_index + 1}: {frame.event}
              </span>
              <span className="shrink-0 font-mono font-medium text-gray-950">
                {frame.frame_idx}
              </span>
            </div>
          </div>
        ))}
      </div>

      <Modal
        isOpen={selectedFrame !== null}
        onClose={() => setSelectedFrame(null)}
        title={`${answer.video_id} - frame ${selectedFrame?.frame_idx ?? ''}`}
        size="lg"
      >
        {selectedFrame && (
          <div>
            <VideoPlayer
              videoId={answer.video_id}
              timestamp={selectedFrame.timestamp ?? 0}
              seekToTime={selectedFrame.timestamp ?? undefined}
              className="w-full"
            />
            <p className="mt-3 text-sm text-gray-700">
              E{selectedFrame.event_index + 1}: {selectedFrame.event}
              {selectedFrame.timestamp !== null && (
                <span className="ml-2 text-gray-500">
                  {formatTimestamp(selectedFrame.timestamp)}
                </span>
              )}
            </p>
          </div>
        )}
      </Modal>
    </article>
  );
}
