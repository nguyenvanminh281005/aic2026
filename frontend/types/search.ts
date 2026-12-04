export interface FrameResult {
  frame_id: string;
  video_id: string;
  frame_idx: number;
  fps: number;
  timestamp: number;
  image_url: string;
  score: number | null;
}
