export interface TrakeSearchRequest {
  events: string[];
  initial_frames_per_event: number;
  candidate_videos: number;
  top_videos: number;
  lambda_per_second: number;
  refine: boolean;
  refine_window_seconds: number;
  coarse_stride: number;
  refine_radius_frames: number;
  peaks_per_event: number;
  candidates_per_event: number;
  min_candidate_gap: number;
  max_answers: number;
}

export interface TrakeFrame {
  event_index: number;
  event: string;
  frame_idx: number;
  timestamp: number | null;
  fps: number | null;
  image_url: string;
  score?: number;
}

export interface TrakeRankedVideo {
  rank: number;
  video_id: string;
  score: number;
  coarse_frames: TrakeFrame[];
}

export interface TrakeAnswer {
  rank: number;
  video_id: string;
  score: number;
  video_score: number;
  frame_ids: number[];
  csv_line: string;
  frames: TrakeFrame[];
}

export interface TrakeTimings {
  candidate_retrieval_seconds?: number;
  dante_seconds?: number;
  refinement_seconds?: number;
  total_seconds?: number;
}

export interface TrakeSearchResponse {
  events: string[];
  ranked_videos: TrakeRankedVideo[];
  answers: TrakeAnswer[];
  warnings: string[];
  timings: TrakeTimings;
}

export type TrakeConfig = Omit<TrakeSearchRequest, "events">;
