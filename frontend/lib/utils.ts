export function cn(...classes: (string | false | null | undefined)[]): string {
  return classes.filter(Boolean).join(" ");
}

/** Converts seconds, "14.2", "MM:SS" or "HH:MM:SS" into seconds. */
export function timestampToSeconds(timestamp: string | number | null | undefined): number {
  if (timestamp === null || timestamp === undefined) return 0;
  if (typeof timestamp === "number") return Number.isFinite(timestamp) ? Math.max(0, timestamp) : 0;
  const seconds = timestamp
    .trim()
    .split(":")
    .reduce((total, part) => total * 60 + (parseFloat(part) || 0), 0);
  return Math.max(0, seconds);
}

/** Formats any supported timestamp as HH:MM:SS. */
export function formatTimestamp(timestamp: string | number | null | undefined): string {
  const total = Math.floor(timestampToSeconds(timestamp));
  return [Math.floor(total / 3600), Math.floor((total % 3600) / 60), total % 60]
    .map((part) => String(part).padStart(2, "0"))
    .join(":");
}

export function downloadTextFile(filename: string, contents: string) {
  const url = URL.createObjectURL(new Blob([contents], { type: "text/csv;charset=utf-8" }));
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  anchor.click();
  URL.revokeObjectURL(url);
}
