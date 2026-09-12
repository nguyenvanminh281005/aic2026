/**
 * Format timestamp to HH:MM:SS format
 * Accepts string (HH:MM:SS, MM:SS, or "14.2") and number (seconds)
 */
export const formatTimestamp = (timestamp: string | number | undefined | null): string => {
  if (timestamp === undefined || timestamp === null) {
    return "00:00:00";
  }

  let totalSeconds: number;
  if (typeof timestamp === 'number') {
    totalSeconds = timestamp;
  } else {
    const str = String(timestamp).trim();
    if (!str) return "00:00:00";
    if (str.includes(':')) {
      const parts = str.split(':');
      if (parts.length === 3) return str;
      if (parts.length === 2) return `00:${parts[0].padStart(2, '0')}:${parts[1].padStart(2, '0')}`;
    }
    totalSeconds = parseFloat(str);
  }

  if (isNaN(totalSeconds) || totalSeconds < 0) {
    return "00:00:00";
  }

  const hours = Math.floor(totalSeconds / 3600);
  const minutes = Math.floor((totalSeconds % 3600) / 60);
  const seconds = Math.floor(totalSeconds % 60);

  const pad = (num: number) => num.toString().padStart(2, '0');
  return `${pad(hours)}:${pad(minutes)}:${pad(seconds)}`;
};

/**
 * Convert timestamp to seconds
 * Accepts both string ("14.2", "MM:SS", "HH:MM:SS") and number (seconds)
 */
export const timestampToSeconds = (timestamp: string | number | undefined | null): number => {
  if (timestamp === undefined || timestamp === null) {
    return 0;
  }

  if (typeof timestamp === 'number') {
    return isNaN(timestamp) ? 0 : Math.max(0, timestamp);
  }

  const str = String(timestamp).trim();
  if (!str) return 0;

  // If numeric string like "14.2" or "120"
  if (!str.includes(':')) {
    const num = parseFloat(str);
    return isNaN(num) ? 0 : Math.max(0, num);
  }

  // If colon separated
  const parts = str.split(':').map((p) => parseFloat(p) || 0);
  if (parts.length === 3) {
    const [h, m, s] = parts;
    return h * 3600 + m * 60 + s;
  } else if (parts.length === 2) {
    const [m, s] = parts;
    return m * 60 + s;
  } else if (parts.length === 1) {
    return parts[0];
  }
  return 0;
};
