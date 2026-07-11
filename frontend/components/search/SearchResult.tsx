import { VideoResult, FrameResult, Flickr30kImageResult } from '@/types/search';
import Card from '@/components/ui/Card';
import LoadingSpinner from '@/components/ui/LoadingSpinner';
import FrameResultRow from './FrameResultRow';
import ImageResultRow from './ImageResultRow'; // Import the new component

interface SearchResultProps {
  results: VideoResult[] | FrameResult[] | Flickr30kImageResult[];
  isLoading: boolean;
  isEmpty: boolean;
  resultType?: 'video' | 'frame' | 'flickr30k'; // Add 'flickr30k' as a result type
  dataset: string; // Add dataset prop
}

// Helper function to group frames by video_id
function groupFramesByVideo(frames: FrameResult[]): Map<string, FrameResult[]> {
  const grouped = new Map<string, FrameResult[]>();
  
  frames.forEach(frame => {
    const videoFrames = grouped.get(frame.video_id) || [];
    videoFrames.push(frame);
    grouped.set(frame.video_id, videoFrames);
  });

  // Sort frames within each video by score (descending)
  grouped.forEach((frames, videoId) => {
    frames.sort((a, b) => b.score - a.score);
  });

  return grouped;
}

// Helper function to sort videos by their top frame score
function sortVideosByTopScore(groupedFrames: Map<string, FrameResult[]>): [string, FrameResult[]][] {
  return Array.from(groupedFrames.entries())
    .sort((a, b) => {
      const topScoreA = a[1][0].score;
      const topScoreB = b[1][0].score;
      return topScoreB - topScoreA;
    });
}

export default function SearchResult({ 
  results, 
  isLoading, 
  isEmpty,
  resultType = 'video',
  dataset, // Destructure dataset prop
}: SearchResultProps) {
  if (isLoading) {
    return (
      <div className="flex justify-center py-20">
        <LoadingSpinner />
      </div>
    );
  }

  if (isEmpty) {
    return (
      <div className="flex flex-col items-center py-20 text-gray-500">
        <p className="text-lg">Chưa có kết quả tìm kiếm</p>
        <p className="text-sm mt-2">Nhập câu truy vấn hoặc upload ảnh để bắt đầu</p>
      </div>
    );
  }

  // Render Flickr30k image results
  if (dataset === 'flickr30k') {
    const flickrResults = results as Flickr30kImageResult[];
    // Sort flickr results by score
    flickrResults.sort((a, b) => b.score - a.score);

    return (
      <div className="space-y-6">
        <div className="flex justify-between items-center">
          <h2 className="text-lg font-semibold text-gray-900">
            Kết quả ({flickrResults.length} hình ảnh từ Flickr30k)
          </h2>
        </div>
        
        <div className="flex flex-wrap gap-4"> {/* Use flex-wrap for image grid */}
          {flickrResults.map((image) => (
            <ImageResultRow
              key={image.id}
              image={image}
              dataset={dataset}
            />
          ))}
        </div>
      </div>
    );
  }

  // Render frame results (existing logic, with dataset passed)
  if (resultType === 'frame') {
    const frameResults = results as FrameResult[];
    const groupedFrames = groupFramesByVideo(frameResults);
    const sortedVideos = sortVideosByTopScore(groupedFrames);

    return (
      <div className="space-y-6">
        <div className="flex justify-between items-center">
          <h2 className="text-lg font-semibold text-gray-900">
            Kết quả ({frameResults.length} frames từ {sortedVideos.length} videos)
          </h2>
        </div>
        
        {sortedVideos.map(([videoId, frames]) => (
          <FrameResultRow
            key={videoId}
            videoId={videoId}
            frames={frames}
            dataset={dataset} // Pass dataset here
          />
        ))}
      </div>
    );
  }

  // Render video results (existing logic)
  const videoResults = results as VideoResult[];
  return (
    <div className="space-y-4">
      <div className="flex justify-between items-center">
        <h2 className="text-lg font-semibold text-gray-900">
          Kết quả ({videoResults.length})
        </h2>
      </div>
      
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-4">
        {videoResults.map((result) => (
          <Card key={result.id} className="overflow-hidden hover:shadow-md transition-shadow">
            <div className="aspect-video bg-gray-200 relative">
              {result.thumbnail && (
                <img
                  src={result.thumbnail}
                  alt={result.title}
                  className="w-full h-full object-cover"
                />
              )}
            </div>
            <div className="p-3">
              <h3 className="text-sm font-medium text-gray-900 line-clamp-2">
                {result.title}
              </h3>
              {result.timestamp !== undefined && (
                <p className="text-xs text-gray-500 mt-1">
                  Timestamp: {result.timestamp}s
                </p>
              )}
              {result.score !== undefined && (
                <p className="text-xs text-blue-600 mt-1">
                  Score: {result.score.toFixed(2)}
                </p>
              )}
            </div>
          </Card>
        ))}
      </div>
    </div>
  );
}

