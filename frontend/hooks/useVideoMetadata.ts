"use client";

import { getVideoMetadata } from "@/lib/api";
import { useAsync } from "./useAsync";

export const isCompleteVideoId = (videoId: string) => /^[A-Z]\d{2}_V\d{3}$/.test(videoId);

export function useVideoMetadata(videoId: string) {
  const { data, error, isLoading } = useAsync(isCompleteVideoId(videoId) ? videoId : null, getVideoMetadata);
  return { metadata: data, error, isLoading };
}
