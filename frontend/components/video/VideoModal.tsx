import Modal from "@/components/ui/Modal";
import { formatTimestamp } from "@/lib/utils";
import VideoPlayer from "./VideoPlayer";

interface VideoModalProps {
  videoId: string;
  frameIdx: number;
  fps: number;
  caption?: string;
  onClose: () => void;
}

export default function VideoModal({ videoId, frameIdx, fps, caption, onClose }: VideoModalProps) {
  const startSeconds = frameIdx / fps;
  return (
    <Modal title={`${videoId} · frame ${frameIdx}`} onClose={onClose}>
      <VideoPlayer videoId={videoId} startSeconds={startSeconds} autoPlay />
      <p className="mt-2 font-mono text-xs text-fg-muted">
        {formatTimestamp(startSeconds)} · {fps.toFixed(2)} FPS
      </p>
      {caption && <p className="mt-2 text-sm">{caption}</p>}
    </Modal>
  );
}
