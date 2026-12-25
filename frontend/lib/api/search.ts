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

interface Health {
  text_filters: TextFilters;
  models_loaded: { siglip2: boolean; pe_core: boolean };
}

/** Which optional text filters the current index has data for. */
export async function getTextFilters(): Promise<TextFilters> {
  const { data } = await apiClient.get<Health>("/api/health");
  return data.text_filters;
}

/** False while the two models every search needs are off the GPU. */
export async function getModelsAwake(): Promise<boolean> {
  const { data } = await apiClient.get<Health>("/api/health");
  return data.models_loaded.siglip2 && data.models_loaded.pe_core;
}

export interface ExamplePrompt {
  label: string;
  query: string;
  image_url: string;
}

export interface Collection {
  videos: number;
  hours: number;
  examples: ExamplePrompt[];
}

/** The size of the video collection, and prompts whose answers are ready. */
export async function getCollection(): Promise<Collection> {
  const { data } = await apiClient.get<Collection>("/api/examples");
  return data;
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
