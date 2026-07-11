/**
 * Format timestamp to HH:MM:SS format
 * Accepts both string (HH:MM:SS) and number (seconds)
 */
export const formatTimestamp = (timestamp: string | number): string => {
  if (typeof timestamp === 'string') {
    return timestamp;
  }
  
  // Convert seconds to HH:MM:SS
  const hours = Math.floor(timestamp / 3600);
  const minutes = Math.floor((timestamp % 3600) / 60);
  const seconds = Math.floor(timestamp % 60);
  
  const pad = (num: number) => num.toString().padStart(2, '0');
  
  return `${pad(hours)}:${pad(minutes)}:${pad(seconds)}`;
};

/**
 * Convert timestamp to seconds
 * Accepts both string (HH:MM:SS) and number (seconds)
 */
export const timestampToSeconds = (timestamp: string | number): number => {
  if (typeof timestamp === 'number') {
    return timestamp;
  }
  
  const parts = timestamp.split(":");
  const hours = parseInt(parts[0] || "0");
  const minutes = parseInt(parts[1] || "0");
  const seconds = parseFloat(parts[2] || "0");
  return hours * 3600 + minutes * 60 + seconds;
};
