export type QueryType = "kis" | "qa" | "trake";

export interface CSVConfig {
  queryType: QueryType;
  videoName: string;
  frameIdx: string;
  timestamp: string;
  answer: string;
  increment: string;
  numRows: string;
  trakeFrames: string[];
}

/** An uploaded query text together with its own configuration. */
export interface QueryFile extends CSVConfig {
  name: string;
  content: string;
}

export interface CSVPreviewData {
  headers: string[];
  rows: string[][];
}
