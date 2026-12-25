export interface FrameResult {
  frame_id: string;
  video_id: string;
  frame_idx: number;
  fps: number;
  timestamp: number;
  image_url: string;
  score: number | null;
  video_label?: string | null;
  video_duration?: number | null;
  /** Title of the news story on screen around this frame. */
  headline?: string | null;
  /** The prompt matched that story's headline. */
  headline_match?: boolean;
  /** Second to start playing from when it is not the frame itself (start of a lecture slide). */
  play_from?: number | null;
}

/** How the backend understood a prompt. */
export interface PromptReading {
  searched: string;
  restored: boolean;
  suggestions: string[];
  translation: string | null;
}

export interface TextSearchResult {
  frames: FrameResult[];
  reading: PromptReading;
}
