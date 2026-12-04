import { CSVConfig, CSVPreviewData, QueryFile, QueryType } from "@/types/csv";

export const DEFAULT_CSV_CONFIG: CSVConfig = {
  queryType: "kis",
  videoName: "",
  frameIdx: "0",
  timestamp: "00:00:00",
  answer: "",
  increment: "30",
  numRows: "10",
  trakeFrames: ["0", "30", "60"],
};

export const QUERY_TYPES: readonly { value: QueryType; label: string }[] = [
  { value: "kis", label: "KIS" },
  { value: "qa", label: "Q&A" },
  { value: "trake", label: "TRAKE" },
];

function detectQueryType(filename: string): QueryType {
  const name = filename.toLowerCase();
  if (name.includes("trake")) return "trake";
  if (name.includes("qa")) return "qa";
  return "kis";
}

export function createQueryFile(name: string, content: string): QueryFile {
  return { ...DEFAULT_CSV_CONFIG, name, content: content.trim(), queryType: detectQueryType(name) };
}

export function buildPreview(config: CSVConfig): CSVPreviewData {
  const { queryType, videoName, answer } = config;
  const start = parseInt(config.frameIdx, 10) || 0;
  const step = parseInt(config.increment, 10) || 30;
  const count = Math.min(Math.max(parseInt(config.numRows, 10) || 10, 0), 1000);
  const bases = queryType === "trake" ? config.trakeFrames.map((frame) => parseInt(frame, 10) || 0) : [start];

  const headers = ["Video ID", ...(queryType === "trake" ? bases.map((_, i) => `Frame ${i + 1}`) : ["Frame"])];
  if (queryType === "qa") headers.push("Answer");

  const rows = Array.from({ length: count }, (_, row) => {
    const cells = [videoName, ...bases.map((base) => String(base + row * step))];
    if (queryType === "qa") cells.push(answer);
    return cells;
  });

  return { headers, rows };
}

/** Submission files have no header row; only the Q&A answer column is quoted. */
export function toCsvText(queryType: QueryType, { rows }: CSVPreviewData): string {
  return rows
    .map((row) => (queryType === "qa" ? `${row[0]}, ${row[1]}, "${row[2]}"` : row.join(", ")) + "\n")
    .join("");
}

export function csvFilename(config: CSVConfig, queryFileName?: string): string {
  if (queryFileName) return `${queryFileName.replace(/\.[^/.]+$/, "")}.csv`;
  return `${config.videoName || "result"}_${config.queryType}_query.csv`;
}
