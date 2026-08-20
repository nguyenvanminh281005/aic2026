export interface SearchQuery {
  text: string;
  ocr: string;
  asr: string;
  imageUrl: string;
  uploadedImage?: File;
}

export interface VideoResult {
  id: string;
  videoId: string;
  thumbnail: string;
  title: string;
  timestamp?: number;
  score?: number;
}

export interface FrameResult {
  frame_id: string;
  video_id: string;
  frame_idx: number;
  fps?: number;
  timestamp: string | number;
  start_time: number;
  end_time: number;
  image_url: string;
  score: number;
  ocr_text: string;
  asr_text: string;
  object_text: string;
}

export interface SearchResponse {
  results: VideoResult[];
  total: number;
}

export interface FrameSearchResponse {
  results: FrameResult[];
  total: number;
}

export interface Flickr30kImageResult {
  id: string;
  image_id: string;
  filename: string;
  caption: string;
  embedding: number[];
  score: number; // Add score for sorting
}
