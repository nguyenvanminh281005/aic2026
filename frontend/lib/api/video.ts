import { FrameResult } from "@/types/search";
import { VideoMetadata } from "@/types/video";
import { apiClient, mediaUrl } from "./client";

export async function getVideoFrames(videoId: string): Promise<FrameResult[]> {
  const { data } = await apiClient.get<FrameResult[]>(`/api/videos/${encodeURIComponent(videoId)}/frames`);
  return data;
}

export const videoStreamUrl = (videoId: string) => mediaUrl(`/api/videos/${encodeURIComponent(videoId)}/stream`);

export async function getVideoMetadata(videoId: string): Promise<VideoMetadata> {
  const { data } = await apiClient.get<VideoMetadata>(`/api/videos/${encodeURIComponent(videoId)}/metadata`);
  return data;
}
