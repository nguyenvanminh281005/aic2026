"use client";

import { Film } from "lucide-react";
import Alert from "@/components/ui/Alert";
import Button from "@/components/ui/Button";
import Card from "@/components/ui/Card";
import EmptyState from "@/components/ui/EmptyState";
import Spinner from "@/components/ui/Spinner";
import type { FramePosition, useFrameCursor } from "@/hooks/useFrameCursor";
import { isCompleteVideoId, useVideoMetadata } from "@/hooks/useVideoMetadata";
import VideoPlayer from "./VideoPlayer";

const SAMPLE_VIDEOS = ["L21_V001", "L22_V001", "L24_V002"];

interface VideoInspectorProps {
  videoId: string;
  position: FramePosition;
  video: ReturnType<typeof useVideoMetadata>;
  cursor: ReturnType<typeof useFrameCursor>;
  onPickSample: (videoId: string) => void;
}

/** Video preview with frame-accurate stepping, used to pick the answer frame. */
export default function VideoInspector({ videoId, position, video, cursor, onPickSample }: VideoInspectorProps) {
  if (!isCompleteVideoId(videoId)) {
    return (
      <Card className="border-dashed">
        <EmptyState icon={Film} title="Chưa chọn video" description="Nhập Video ID (ví dụ L21_V001) hoặc chọn một video mẫu để xem và chọn frame.">
          {SAMPLE_VIDEOS.map((sample) => (
            <Button key={sample} variant="secondary" size="sm" className="font-mono" onClick={() => onPickSample(sample)}>
              {sample}
            </Button>
          ))}
        </EmptyState>
      </Card>
    );
  }

  if (video.isLoading) return <Spinner label="Đang tải thông tin video..." />;
  if (video.error || !video.metadata) return <Alert>{video.error ?? "Không đọc được video."}</Alert>;

  const { metadata } = video;
  const steps = [
    { label: "-5s", title: "Lùi 5 giây", run: () => cursor.stepSeconds(-5) },
    { label: "-1s", title: "Lùi 1 giây", run: () => cursor.stepSeconds(-1) },
    { label: "-1 frame", title: "Lùi 1 frame", run: () => cursor.stepFrame(-1) },
    { label: "+1 frame", title: "Tiến 1 frame", run: () => cursor.stepFrame(1) },
    { label: "+1s", title: "Tiến 1 giây", run: () => cursor.stepSeconds(1) },
    { label: "+5s", title: "Tiến 5 giây", run: () => cursor.stepSeconds(5) },
  ];

  return (
    <Card className="space-y-3 p-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="font-mono text-sm font-semibold">{videoId}</h2>
        <p className="font-mono text-sm">
          <span className="font-semibold text-primary">#{position.frameIdx || 0}</span>
          <span className="text-fg-muted"> · {position.timestamp || "00:00:00"}</span>
        </p>
      </div>

      <VideoPlayer videoId={videoId} seek={cursor.seek} onTimeUpdate={cursor.onPlayerTime} />

      <div className="flex flex-wrap justify-center gap-1.5" role="group" aria-label="Bước frame">
        {steps.map((step) => (
          <Button key={step.label} variant="secondary" size="sm" className="font-mono" title={step.title} aria-label={step.title} onClick={step.run}>
            {step.label}
          </Button>
        ))}
      </div>

      <dl className="grid grid-cols-2 gap-2 sm:grid-cols-4">
        {[
          ["FPS", metadata.fps.toFixed(2)],
          ["Thời lượng", `${metadata.duration.toFixed(1)}s`],
          ["Độ phân giải", `${metadata.width}×${metadata.height}`],
          ["Số frame", metadata.frame_count],
        ].map(([term, value]) => (
          <div key={term} className="rounded-lg bg-surface-2 p-2">
            <dt className="text-xs text-fg-muted">{term}</dt>
            <dd className="font-mono text-sm font-semibold">{value}</dd>
          </div>
        ))}
      </dl>
    </Card>
  );
}
