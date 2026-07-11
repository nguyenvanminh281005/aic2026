"use client";

import Image from "next/image";
import Link from "next/link";
import Card from "@/components/ui/Card";
import { Image as ImageIcon } from "lucide-react";
import { getFullImageUrl } from "@/lib/api";

interface Flickr30kImageResult {
  id: string;
  image_id: string;
  filename: string;
  caption: string;
  embedding: number[]; // Assuming embedding is an array of numbers
  image_url?: string; // Optional, if the backend provides a direct URL
}

interface ImageResultRowProps {
  image: Flickr30kImageResult;
  dataset: string; // To differentiate between datasets if needed
}

export default function ImageResultRow({ image, dataset }: ImageResultRowProps) {
  // Determine the actual image URL. Always use getFullImageUrl to ensure 
  // the backend URL is prepended for relative paths.
  const imageUrl = getFullImageUrl(image.image_url || image.filename, dataset);

  return (
    <Card className="flex-shrink-0 w-48 transition-all hover:shadow-lg">
      <div className="relative">
        <Image
          src={imageUrl}
          alt={`Image ${image.filename}`}
          width={192}
          height={108}
          className="w-full h-auto rounded-t-lg object-cover"
          unoptimized
        />
        {/* You can add a TOP label here if needed, similar to FrameResultRow */}
      </div>

      <div className="p-2">
        {/* Image Name / ID */}
        <div className="text-black text-xs font-medium text-center mb-1.5 truncate">
          {image.filename || image.image_id}
        </div>
        {/* Action Buttons - Only Similarity */}
        <div className="grid grid-cols-1 gap-1">
          <Link
            href={`/similarity?image_id=${image.image_id}&image_url=${encodeURIComponent(imageUrl)}&dataset=${dataset}`}
            className="flex-1"
            title="Similarity"
          >
            <button className="w-full bg-gray-200 hover:bg-gray-300 text-gray-900 text-xs py-1.5 px-1 rounded flex items-center justify-center transition-colors">
              <ImageIcon className="w-3 h-3" />
            </button>
          </Link>
        </div>
      </div>
    </Card>
  );
}
