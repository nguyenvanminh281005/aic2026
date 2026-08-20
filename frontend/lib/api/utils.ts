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

export const getFullImageUrl = (imageUrl: string | undefined | null, dataset?: string): string => {
  if (!imageUrl) return '';

  // If already a full URL, return as-is
  if (imageUrl.startsWith('http://') || imageUrl.startsWith('https://')) {
    return imageUrl;
  }

  // Handle flickr30k specific image paths
  if (dataset === 'flickr30k') {
    const filename = imageUrl.startsWith('/flickr30k_images/')
      ? imageUrl
      : `/flickr30k_images/${imageUrl.replace(/^\/+/, '')}`;
    return `${API_BASE_URL}${filename}`;
  }

  // Otherwise, normalize path with leading slash
  const path = imageUrl.startsWith('/') ? imageUrl : `/${imageUrl}`;
  return `${API_BASE_URL}${path}`;
};

