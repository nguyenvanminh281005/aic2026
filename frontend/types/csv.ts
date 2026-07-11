export type QueryType = 'kis' | 'qa' | 'trake';

export interface CSVRow {
  videoId: string;
  frameIdx: number;
  answer?: string; // For QA type
  trakeFrames?: number[]; // For TRAKE type (multiple frame indices)
}

export interface CSVConfig {
  queryType: QueryType;
  videoName: string;
  startFrameIdx: number;
  increment: number; // Frame increment for subsequent rows
  numRows: number; // Number of rows to generate
  trakeColumns?: number; // Number of TRAKE columns (for TRAKE type)
  queryText?: string; // The query question (for QA type)
}

export interface CSVPreviewData {
  headers: string[];
  rows: string[][];
}
