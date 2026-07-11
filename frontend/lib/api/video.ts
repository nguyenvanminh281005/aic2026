import apiClient from './client';

export interface VideoMetadata {
  fps: number;
  duration: number;
  width: number;
  height: number;
  frame_count: number;
  codec: string;
  success: boolean;
}

export const fetchVideoSummary = async (videoId: string) => {
  try {
    const response = await apiClient.get(`/video-summary/${videoId}`);
    return response.data;
  } catch (error) {
    console.error('Error in fetchVideoSummary:', error);
    throw error;
  }
};

export const fetchVideoList = async () => {
  try {
    const response = await apiClient.get('/videos');
    return response.data.videos;
  } catch (error) {
    console.error('Error in fetchVideoList:', error);
    throw error;
  }
};

export const getVideoMetadata = async (videoName: string): Promise<VideoMetadata> => {
  try {
    console.log('🔍 Fetching video metadata for:', videoName);
    const response = await apiClient.get(`/video-metadata/${videoName}`);
    console.log('✅ Video metadata:', response.data);
    return response.data;
  } catch (error) {
    console.error('Error in getVideoMetadata:', error);
    throw error;
  }
};
