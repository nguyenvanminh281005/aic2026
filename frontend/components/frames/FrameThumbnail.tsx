/* eslint-disable @next/next/no-img-element -- frames come straight from the retrieval backend */
import { Play } from "lucide-react";
import { mediaUrl } from "@/lib/api";

interface FrameThumbnailProps {
  src: string;
  alt: string;
  onPlay: () => void;
}

export default function FrameThumbnail({ src, alt, onPlay }: FrameThumbnailProps) {
  return (
    <button
      type="button"
      onClick={onPlay}
      aria-label={`Phát video: ${alt}`}
      className="group relative block aspect-video w-full overflow-hidden bg-surface-2"
    >
      <img src={mediaUrl(src)} alt="" loading="lazy" decoding="async" className="size-full object-cover" />
      <span className="absolute inset-0 flex items-center justify-center transition-colors group-hover:bg-black/35 group-focus-visible:bg-black/35">
        <Play className="size-8 text-white opacity-0 transition-opacity group-hover:opacity-100 group-focus-visible:opacity-100" aria-hidden="true" />
      </span>
    </button>
  );
}
