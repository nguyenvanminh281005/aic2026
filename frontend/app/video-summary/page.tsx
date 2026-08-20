"use client";

import { useEffect, useState, Suspense } from "react";
import { useSearchParams } from "next/navigation";
import { FrameResult } from "@/types/search";
import { fetchFramesByVideoId, getFullImageUrl } from "@/lib/api";
import LoadingSpinner from "@/components/ui/LoadingSpinner";
import Card from "@/components/ui/Card";
import Image from "next/image";
import Link from "next/link";
import { ArrowLeft, Play, Image as ImageIcon } from "lucide-react";
import Modal from "@/components/ui/Modal";
import VideoPlayer from "@/components/search/VideoPlayer";
import { formatTimestamp } from "@/lib/utils";

function VideoSummaryContent() {
  const searchParams = useSearchParams();
  const videoId = searchParams.get("video_id");

  const [frames, setFrames] = useState<FrameResult[]>([]);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [selectedFrame, setSelectedFrame] = useState<FrameResult | null>(null);
  const [isVideoModalOpen, setIsVideoModalOpen] = useState(false);

  useEffect(() => {
    const fetchFrames = async () => {
      if (!videoId) {
        setError("No video ID provided");
        setIsLoading(false);
        return;
      }

      try {
        setIsLoading(true);
        console.log("🔍 Fetching all frames for video:", videoId);
        const response = await fetchFramesByVideoId(videoId);
        
        console.log("✅ Frames loaded:", response.length);
        setFrames(response);
      } catch (err: any) {
        console.error("❌ Error fetching frames:", err);
        setError(err.message || "Failed to fetch video frames");
      } finally {
        setIsLoading(false);
      }
    };

    fetchFrames();
  }, [videoId]);

  const handlePlayVideo = (frame: FrameResult) => {
    setSelectedFrame(frame);
    setIsVideoModalOpen(true);
  };

  return (
    <main className="h-full bg-gray-50 overflow-hidden">
      <div className="h-full px-4 sm:px-6 lg:px-8 py-4">
        <div className="h-full flex flex-col">
          {/* Header - Fixed */}
          <div className="mb-4 flex-shrink-0">
            <Link
              href="/search"
              className="inline-flex items-center gap-2 text-blue-600 hover:text-blue-800 mb-2"
            >
              <ArrowLeft className="w-4 h-4" />
              Quay lại tìm kiếm
            </Link>
            <h1 className="text-2xl font-bold text-gray-900">
              Video Summary
            </h1>
            <p className="text-sm text-gray-600 mt-1">
              Video ID: {videoId || "Unknown"}
            </p>
            {!isLoading && frames.length > 0 && (
              <p className="text-sm text-gray-600 mt-1">
                Tổng số frames: {frames.length}
              </p>
            )}
          </div>

          {/* Error Message */}
          {error && (
            <div className="mb-4 p-4 bg-red-50 border border-red-200 rounded-md max-w-2xl flex-shrink-0">
              <p className="text-sm text-red-600">{error}</p>
            </div>
          )}

          {/* Loading State */}
          {isLoading && (
            <div className="flex-1 flex justify-center items-center">
              <LoadingSpinner />
            </div>
          )}

          {/* Frames Grid - Scrollable */}
          {!isLoading && !error && frames.length === 0 && (
            <div className="flex-1 flex flex-col justify-center items-center text-gray-500">
              <p className="text-lg">Không tìm thấy frame nào</p>
              <p className="text-sm mt-2">Video này không có frame hoặc chưa được xử lý</p>
            </div>
          )}

          {!isLoading && frames.length > 0 && (
            <div className="flex-1 overflow-y-auto">
              <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5 xl:grid-cols-6 2xl:grid-cols-8 gap-3">
                {frames.map((frame, index) => (
                  <Card
                    key={frame.frame_id}
                    className="transition-all hover:shadow-lg"
                  >
                    <div className="relative">
                      <Image
                        src={getFullImageUrl(frame.image_url)}
                        alt={`Frame ${frame.frame_id}`}
                        width={192}
                        height={108}
                        className="w-full h-auto rounded-t-lg object-cover"
                        unoptimized
                      />
                      <div className="absolute top-1 left-1 bg-blue-600 text-white text-xs font-semibold px-1.5 py-0.5 rounded">
                        #{index + 1}
                      </div>
                      <div className="absolute bottom-0 left-0 right-0 bg-black bg-opacity-60 text-white text-xs px-1.5 py-0.5 text-center">
                        {formatTimestamp(frame.timestamp)}
                      </div>
                    </div>

                    <div className="p-2">
                      {/* Action Buttons */}
                      <div className="flex gap-1">
                        <button
                          onClick={() => handlePlayVideo(frame)}
                          className="flex-1 bg-blue-600 hover:bg-blue-700 text-white text-xs py-1.5 px-2 rounded flex items-center justify-center gap-1 transition-colors"
                          title="Play Video"
                        >
                          <Play className="w-3 h-3" />
                        </button>

                        <Link
                          href={`/similarity?frame_id=${frame.frame_id}&image_url=${encodeURIComponent(getFullImageUrl(frame.image_url))}`}
                          className="flex-1"
                          title="Similarity Search"
                        >
                          <button className="w-full bg-gray-200 hover:bg-gray-300 text-gray-900 text-xs py-1.5 px-2 rounded flex items-center justify-center gap-1 transition-colors">
                            <ImageIcon className="w-3 h-3" />
                          </button>
                        </Link>
                      </div>

                      {/* Additional Info */}
                      {frame.score !== undefined && (
                        <p className="text-xs text-blue-600 mt-1 text-center">
                          {/* Score: {frame.score.toFixed(2)} */}
                        </p>
                      )}
                    </div>
                  </Card>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Video Player Modal */}
      <Modal
        isOpen={isVideoModalOpen}
        onClose={() => setIsVideoModalOpen(false)}
        title={`Playing: ${selectedFrame?.video_id || videoId}`}
        size="lg"
      >
        {selectedFrame && (
          <VideoPlayer
            videoId={selectedFrame.video_id}
            frameIdx={selectedFrame.frame_idx}
            shotId={selectedFrame.frame_id}
            timestamp={selectedFrame.timestamp}
            className="w-full"
          />
        )}
      </Modal>
    </main>
  );
}

export default function VideoSummaryPage() {
  return (
    <Suspense fallback={<LoadingSpinner />}>
      <VideoSummaryContent />
    </Suspense>
  );
}
