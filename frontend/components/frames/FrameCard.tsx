"use client";

import Link from "next/link";
import { FileSpreadsheet, Film, Images } from "lucide-react";
import { buttonClass } from "@/components/ui/Button";
import Card from "@/components/ui/Card";
import { cn, formatTimestamp } from "@/lib/utils";
import { FrameResult } from "@/types/search";
import FrameThumbnail from "./FrameThumbnail";

interface FrameCardProps {
  frame: FrameResult;
  badge?: string;
  showScore?: boolean;
  onPlay: (frame: FrameResult) => void;
  className?: string;
}

export default function FrameCard({ frame, badge, showScore = true, onPlay, className }: FrameCardProps) {
  const position = new URLSearchParams({
    video_id: frame.video_id,
    frame_idx: String(frame.frame_idx),
    timestamp: formatTimestamp(frame.timestamp),
  });
  const actions = [
    { label: "Tìm frame tương tự", icon: Images, href: `/similarity?frame_id=${frame.frame_id}` },
    { label: "Tất cả frame của video", icon: Film, href: `/video-summary?video_id=${frame.video_id}` },
    { label: "Tạo CSV (tab mới)", icon: FileSpreadsheet, href: `/create-csv?${position}`, newTab: true },
  ];

  return (
    <Card className={cn("overflow-hidden transition-colors hover:border-primary", className)}>
      <div className="relative">
        <FrameThumbnail
          src={frame.image_url}
          alt={`${frame.video_id}, frame ${frame.frame_idx}`}
          onPlay={() => onPlay(frame)}
        />
        {badge && (
          <span className="pointer-events-none absolute left-1.5 top-1.5 rounded bg-primary px-1.5 py-0.5 text-xs font-semibold text-on-primary">
            {badge}
          </span>
        )}
        <span className="pointer-events-none absolute bottom-1.5 right-1.5 rounded bg-black/75 px-1.5 py-0.5 font-mono text-xs text-white">
          {formatTimestamp(frame.timestamp)}
        </span>
      </div>
      <div className="p-2">
        <div className="flex items-baseline justify-between gap-2 px-1 text-xs">
          <span className="truncate font-mono font-medium" title={frame.frame_id}>
            #{frame.frame_idx}
          </span>
          {showScore && frame.score !== null && <span className="font-mono text-fg-muted">{frame.score.toFixed(3)}</span>}
        </div>
        {frame.headline && (
          <p
            className={cn("mt-1 line-clamp-2 px-1 text-xs", frame.headline_match ? "font-medium text-fg" : "text-fg-muted")}
            title={frame.headline}
          >
            {frame.headline}
          </p>
        )}
        <div className="mt-1.5 flex justify-end gap-1">
          {actions.map(({ label, icon: Icon, href, newTab }) => (
            <Link
              key={label}
              href={href}
              target={newTab ? "_blank" : undefined}
              title={label}
              aria-label={label}
              className={buttonClass({ variant: "ghost", size: "icon" })}
            >
              <Icon className="size-4" aria-hidden="true" />
            </Link>
          ))}
        </div>
      </div>
    </Card>
  );
}
