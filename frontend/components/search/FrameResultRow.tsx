"use client";

import { useState } from "react";
import Image from "next/image";
import Link from "next/link";
import { FrameResult } from "@/types/search";
import Card from "@/components/ui/Card";
import Modal from '@/components/ui/Modal';
import VideoPlayer from './VideoPlayer';
import { formatTimestamp } from '@/lib/utils';
import Button from "@/components/ui/Button";
import { Play, Image as ImageIcon, Video, FileText, Send } from "lucide-react";
import { getFullImageUrl } from "@/lib/api";

interface FrameResultRowProps {
  videoId: string;
  frames: FrameResult[];
  dataset: string;
}

export default function FrameResultRow({
  videoId,
  frames,
  dataset,
}: FrameResultRowProps) {
  const [selectedFrame, setSelectedFrame] = useState<FrameResult | null>(null);
  const [isVideoModalOpen, setIsVideoModalOpen] = useState(false);
  const [videoFrame, setVideoFrame] = useState<FrameResult | null>(null);

  const topFrame = frames[0];

  const handlePlayVideo = async (frame: FrameResult) => {
    try {
      // Extract frame index from frame_id (e.g., L26_V401_frame_003733)
      const match = frame.frame_id.match(/_frame_(\d+)/) || frame.frame_id.match(/_(\d+)$/);
      if (match) {
        const frameIndex = parseInt(match[1], 10);
        // We need to import getVideoMetadata from '@/lib/api/video' at the top
        const { getVideoMetadata } = await import('@/lib/api/video');
        const metadata = await getVideoMetadata(frame.video_id);
        if (metadata && metadata.fps && metadata.fps > 0) {
          const newTimestamp = frameIndex / metadata.fps;
          setVideoFrame({ ...frame, timestamp: newTimestamp });
          setIsVideoModalOpen(true);
          return;
        }
      }
    } catch (error) {
      console.error("Failed to get video metadata for accurate seeking:", error);
    }
    
    // Fallback if parsing or metadata fetch fails
    setVideoFrame(frame);
    setIsVideoModalOpen(true);
  };

  const handleCreateCSV = (frame: FrameResult) => {
    // Navigate to create-csv page with frame data
    const params = new URLSearchParams({
      video_id: frame.video_id,
      frame_idx: frame.frame_id.split('_').pop() || '0', // Extract frame number from frame_id
      timestamp: frame.timestamp.toString(),
      dataset: dataset, // Include dataset
    });
    window.open(`/create-csv?${params.toString()}`, '_blank');
  };

  const handleSubmitResult = (frame: FrameResult) => {
    // Navigate to submit-result page with frame data
    const params = new URLSearchParams({
      video_id: frame.video_id,
      frame_idx: frame.frame_id.split('_').pop() || '0', // Extract frame number from frame_id
      timestamp: frame.timestamp.toString(),
      dataset: dataset, // Include dataset
    });
    window.open(`/submit-result?${params.toString()}`, '_blank');
  };

  return (
    <div className="mb-0">
      {/* Video Title - Horizontal */}
      <div className="mb-1">
        <span className="text-xs font-semibold text-gray-700">
          {videoId}
        </span>
      </div>
      
      {/* Horizontal scrollable frames */}
      <div className="flex gap-2 overflow-x-auto pb-2">
        {frames.map((frame, index) => (
          <Card
            key={frame.frame_id}
            className="flex-shrink-0 w-48 transition-all hover:shadow-lg"
          >
            <div className="relative">
              <Image
                src={getFullImageUrl(frame.image_url, dataset)}
                alt={`Frame ${frame.frame_id}`}
                width={192}
                height={108}
                className="w-full h-auto rounded-t-lg object-cover"
                unoptimized
              />
              {index === 0 && (
                <div className="absolute top-1 left-1 bg-yellow-500 text-white text-xs font-bold px-1.5 py-0.5 rounded">
                  TOP
                </div>
              )}
            </div>

            <div className="p-2">
              {/* Frame Name */}
              <div className="text-black text-xs font-medium text-center mb-1.5 truncate">
                {frame.frame_id}
              </div>
              {/* Action Buttons - Horizontal Layout */}
              <div className="grid grid-cols-5 gap-1">
                <button
                  onClick={() => handlePlayVideo(frame)}
                  className="bg-blue-600 hover:bg-blue-700 text-white text-xs py-1.5 px-1 rounded flex items-center justify-center transition-colors"
                  title="Play Video"
                >
                  <Play className="w-3 h-3" />
                </button>

                <Link
                  href={`/similarity?frame_id=${frame.frame_id}&image_url=${encodeURIComponent(getFullImageUrl(frame.image_url, dataset))}&dataset=${dataset}`}
                  className="flex-1"
                  title="Similarity"
                >
                  <button className="w-full bg-gray-200 hover:bg-gray-300 text-gray-900 text-xs py-1.5 px-1 rounded flex items-center justify-center transition-colors">
                    <ImageIcon className="w-3 h-3" />
                  </button>
                </Link>

                <Link
                  href={`/video-summary?video_id=${frame.video_id}`}
                  className="flex-1"
                  title="Video Summary"
                >
                  <button className="w-full border border-gray-300 hover:bg-gray-50 text-gray-700 text-xs py-1.5 px-1 rounded flex items-center justify-center transition-colors">
                    <Video className="w-3 h-3" />
                  </button>
                </Link>

                <button
                  onClick={() => handleCreateCSV(frame)}
                  className="bg-green-600 hover:bg-green-700 text-white text-xs py-1.5 px-1 rounded flex items-center justify-center transition-colors"
                  title="Create CSV"
                >
                  <FileText className="w-3 h-3" />
                </button>

                <button
                  onClick={() => handleSubmitResult(frame)}
                  className="bg-purple-600 hover:bg-purple-700 text-white text-xs py-1.5 px-1 rounded flex items-center justify-center transition-colors"
                  title="Submit Result"
                >
                  <Send className="w-3 h-3" />
                </button>
              </div>
            </div>
          </Card>
        ))}
      </div>

      {/* Video Player Modal */}
      <Modal
        isOpen={isVideoModalOpen}
        onClose={() => setIsVideoModalOpen(false)}
        title={`Playing: ${videoFrame?.video_id || videoId} - ${videoFrame ? formatTimestamp(videoFrame.timestamp) : ''}`}
        size="lg"
      >
        {videoFrame && (
          <VideoPlayer
            videoId={videoFrame.video_id}
            timestamp={videoFrame.timestamp}
            seekToTime={typeof videoFrame.timestamp === 'number' ? videoFrame.timestamp : undefined}
            className="w-full"
          />
        )}
      </Modal>
    </div>
  );
}
