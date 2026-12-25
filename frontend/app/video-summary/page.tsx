"use client";

import { Suspense, useState } from "react";
import { useSearchParams } from "next/navigation";
import { Film } from "lucide-react";
import FrameCard from "@/components/frames/FrameCard";
import FrameGridSkeleton from "@/components/frames/FrameGridSkeleton";
import PageHeader from "@/components/layout/PageHeader";
import Alert from "@/components/ui/Alert";
import EmptyState from "@/components/ui/EmptyState";
import Spinner from "@/components/ui/Spinner";
import VideoModal from "@/components/video/VideoModal";
import { useAsync } from "@/hooks/useAsync";
import { getVideoFrames } from "@/lib/api";
import { FrameResult } from "@/types/search";

function VideoSummaryContent() {
  const videoId = useSearchParams().get("video_id");
  const { data: frames, error, isLoading } = useAsync(videoId, getVideoFrames);
  const [playing, setPlaying] = useState<FrameResult | null>(null);

  return (
    <div className="p-4 sm:p-6">
      <PageHeader
        back
        title={videoId ? `Video ${videoId}` : "Tổng quan video"}
        description={frames && `${frames.length} keyframe theo thứ tự thời gian`}
      />

      {error && <Alert className="mb-4">{error}</Alert>}
      {isLoading && <FrameGridSkeleton />}
      {(!videoId || frames?.length === 0) && (
        <EmptyState icon={Film} title="Không có frame nào" description="Chưa chọn video, hoặc video chưa được xử lý." />
      )}
      {frames && frames.length > 0 && (
        <ul className="grid grid-cols-[repeat(auto-fill,minmax(13rem,1fr))] gap-3">
          {frames.map((frame) => (
            <li key={frame.frame_id}>
              <FrameCard frame={frame} showScore={false} onPlay={setPlaying} />
            </li>
          ))}
        </ul>
      )}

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

export default function VideoSummaryPage() {
  return (
    <Suspense fallback={<Spinner />}>
      <VideoSummaryContent />
    </Suspense>
  );
}
