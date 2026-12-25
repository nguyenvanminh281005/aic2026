import Modal from "@/components/ui/Modal";
import { formatTimestamp } from "@/lib/utils";
import VideoPlayer from "./VideoPlayer";

interface VideoModalProps {
  videoId: string;
  frameIdx: number;
  fps: number;
  /** Defaults to the frame. */
  startSeconds?: number | null;
  caption?: string;
  onClose: () => void;
}

export default function VideoModal({ videoId, frameIdx, fps, startSeconds, caption, onClose }: VideoModalProps) {
  const start = startSeconds ?? frameIdx / fps;
  return (
    <Modal title={`${videoId} · frame ${frameIdx}`} onClose={onClose}>
      <VideoPlayer videoId={videoId} startSeconds={start} autoPlay />
      <p className="mt-2 font-mono text-xs text-fg-muted">
        {formatTimestamp(start)} · {fps.toFixed(2)} FPS
      </p>
      {caption && <p className="mt-2 text-sm">{caption}</p>}
    </Modal>
  );
}
