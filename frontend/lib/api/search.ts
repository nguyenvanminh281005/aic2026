import { FrameResult } from "@/types/search";
import { apiClient, mediaUrl } from "./client";

export interface TextQuery {
  query: string;
  ocr: string;
  asr: string;
}

export interface TextFilters {
  ocr: boolean;
  asr: boolean;
}

/** Which optional text filters the current index has data for. */
export async function getTextFilters(): Promise<TextFilters> {
  const { data } = await apiClient.get<{ text_filters: TextFilters }>("/api/health");
  return data.text_filters;
}

export async function searchByText(query: TextQuery): Promise<FrameResult[]> {
  const { data } = await apiClient.post<FrameResult[]>("/api/search/text", query);
  return data;
}

export async function searchByImage(file: File): Promise<FrameResult[]> {
  const body = new FormData();
  body.append("file", file);
  const { data } = await apiClient.post<FrameResult[]>("/api/search/image", body);
  return data;
}

export async function searchSimilar(frameId: string): Promise<FrameResult[]> {
  const { data } = await apiClient.get<FrameResult[]>(`/api/frames/${encodeURIComponent(frameId)}/similar`);
  return data;
}

export const keyframeUrl = (frameId: string) => mediaUrl(`/api/frames/${encodeURIComponent(frameId)}.jpg`);
