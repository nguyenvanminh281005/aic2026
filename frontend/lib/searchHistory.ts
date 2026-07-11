// lib/searchHistory.ts
export interface SearchHistoryItem {
  query: string;
  ocr?: string;
  asr?: string;
  imageUrl?: string;
  dataset?: string; // Add dataset field
}

const LAST_SEARCH_KEY = 'goldenball_last_search';
const SEARCH_MODE_KEY = 'goldenball_search_mode';
const LAST_DATASET_KEY = 'goldenball_last_dataset'; // New key for dataset

export const loadLastSearch = (): SearchHistoryItem | null => {
  if (typeof window === 'undefined') return null;
  
  try {
    const stored = localStorage.getItem(LAST_SEARCH_KEY);
    if (!stored) return null;
    return JSON.parse(stored);
  } catch (error) {
    console.error('Error loading last search:', error);
    return null;
  }
};

export const saveLastSearch = (item: SearchHistoryItem) => {
  if (typeof window === 'undefined') return;
  
  // Không lưu nếu tất cả các field đều rỗng
  if (!item.query?.trim() && !item.ocr?.trim() && !item.asr?.trim() && !item.imageUrl?.trim()) {
    // Additionally, don't save if only dataset is present without other search criteria
    if (!item.dataset) {
      return;
    }
  }
  
  try {
    localStorage.setItem(LAST_SEARCH_KEY, JSON.stringify(item));
  } catch (error) {
    console.error('Error saving last search:', error);
  }
};

export const clearLastSearch = () => {
  if (typeof window === 'undefined') return;
  localStorage.removeItem(LAST_SEARCH_KEY);
};

// Search Mode (Auto/Manual) persistence
export const loadSearchMode = (): boolean => {
  // Always return false (manual mode)
  return false;
};

export const saveSearchMode = (isAutoMode: boolean) => {
  // No-op: always use manual mode
};

// Dataset persistence
export const loadLastDataset = (): string => {
  if (typeof window === 'undefined') return 'video'; // Default dataset
  try {
    const stored = localStorage.getItem(LAST_DATASET_KEY);
    return stored || 'video';
  } catch (error) {
    console.error('Error loading last dataset:', error);
    return 'video';
  }
};

export const saveLastDataset = (dataset: string) => {
  if (typeof window === 'undefined') return;
  try {
    localStorage.setItem(LAST_DATASET_KEY, dataset);
  } catch (error) {
    console.error('Error saving last dataset:', error);
  }
};
