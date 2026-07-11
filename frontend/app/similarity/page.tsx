"use client";

import { useEffect, useState, Suspense } from "react";
import { useSearchParams } from "next/navigation";
import { FrameResult } from "@/types/search";
import { findSimilarImagesByUrl } from "@/lib/api";
import SearchResult from "@/components/search/SearchResult";
import LoadingSpinner from "@/components/ui/LoadingSpinner";
import Card from "@/components/ui/Card";
import Image from "next/image";
import Link from "next/link";
import { ArrowLeft } from "lucide-react";

function SimilarityContent() {
  const searchParams = useSearchParams();
  const frameId = searchParams.get("frame_id");
  const imageUrl = searchParams.get("image_url");
  const dataset = searchParams.get("dataset") || "video";

  const [results, setResults] = useState<FrameResult[]>([]);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const fetchSimilarImages = async () => {
      if (!imageUrl) {
        setError("No image URL provided");
        setIsLoading(false);
        return;
      }

      try {
        setIsLoading(true);
        console.log("🔍 Finding similar images for:", imageUrl);
        const response = await findSimilarImagesByUrl(imageUrl, 100, dataset);
        
        // Handle response format
        const data = Array.isArray(response) ? response : response.results || [];
        console.log("✅ Similar images found:", data.length);
        setResults(data);
      } catch (err: any) {
        console.error("❌ Error finding similar images:", err);
        setError(err.message || "Failed to find similar images");
      } finally {
        setIsLoading(false);
      }
    };

    fetchSimilarImages();
  }, [imageUrl, dataset]);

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
              Similarity Search
            </h1>
            <p className="text-sm text-gray-600 mt-1">
              Frame ID: {frameId || "Unknown"}
            </p>
          </div>

          {/* Query Image - Fixed */}
          {imageUrl && (
            <Card className="mb-4 p-4 max-w-md flex-shrink-0">
              <h2 className="text-lg font-semibold mb-3 text-gray-800">
                Query Image
              </h2>
              <Image
                src={imageUrl}
                alt="Query frame"
                width={400}
                height={225}
                className="rounded-lg shadow-md"
                unoptimized
              />
            </Card>
          )}

          {/* Error Message */}
          {error && (
            <div className="mb-4 p-4 bg-red-50 border border-red-200 rounded-md max-w-2xl flex-shrink-0">
              <p className="text-sm text-red-600">{error}</p>
            </div>
          )}

          {/* Results - Scrollable */}
          <div className="flex-1 overflow-y-auto">
            <SearchResult
              results={results}
              isLoading={isLoading}
              isEmpty={!isLoading && results.length === 0}
              dataset={dataset}
              resultType={dataset === "flickr30k" ? "flickr30k" : "frame"}
            />
          </div>
        </div>
      </div>
    </main>
  );
}

export default function SimilarityPage() {
  return (
    <Suspense fallback={<LoadingSpinner />}>
      <SimilarityContent />
    </Suspense>
  );
}
