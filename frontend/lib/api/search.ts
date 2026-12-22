import { FrameResult, TextSearchResult } from "@/types/search";
import { fitForUpload } from "@/lib/images";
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

/** `asTyped` turns off restoring missing Vietnamese accents. */
export async function searchByText(query: TextQuery, asTyped = false): Promise<TextSearchResult> {
  const { data } = await apiClient.post<TextSearchResult>("/api/search/text", { ...query, as_typed: asTyped });
  return data;
}

export async function searchByImage(file: File): Promise<FrameResult[]> {
  const body = new FormData();
  body.append("file", await fitForUpload(file));
  const { data } = await apiClient.post<FrameResult[]>("/api/search/image", body);
  return data;
}

export async function searchSimilar(frameId: string): Promise<FrameResult[]> {
  const { data } = await apiClient.get<FrameResult[]>(`/api/frames/${encodeURIComponent(frameId)}/similar`);
  return data;
}

export const keyframeUrl = (frameId: string) => mediaUrl(`/api/frames/${encodeURIComponent(frameId)}.jpg`);
