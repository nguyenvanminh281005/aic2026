// Language code mapping utilities
const languageCodeMap: Record<string, string> = {
  'en': 'en',
  'vi': 'vi',
  'english': 'en',
  'vietnamese': 'vi',
  // Add more mappings as needed
};

export const getBackendLanguageCode = (frontendCode: string): string => {
  return languageCodeMap[frontendCode.toLowerCase()] || frontendCode;
};

// Get full image URL from relative path
const API_BASE_URL = process.env.NEXT_PUBLIC_BACKEND_URL || 'http://localhost:8000';

export const getFullImageUrl = (imageUrl: string, dataset?: string): string => {
  // If already a full URL, return as-is
  if (imageUrl.startsWith('http://') || imageUrl.startsWith('https://')) {
    return imageUrl;
  }

  // Handle flickr30k specific image paths
  if (dataset === 'flickr30k') {
    // Backend serves flickr30k images from /flickr30k_images/
    // imageUrl might be "/flickr30k_images/filename.jpg" or just "filename.jpg"
    if (imageUrl.startsWith('/flickr30k_images/')) {
      return `${API_BASE_URL}${imageUrl}`;
    }
    return `${API_BASE_URL}/flickr30k_images/${imageUrl}`;
  }

  // Otherwise, prepend the backend URL for general images (e.g., video frames)
  return `${API_BASE_URL}${imageUrl}`;
};
