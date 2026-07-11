import apiClient from './client';
import { FrameResult } from '@/types/search';

export const fetchFrameDetail = async (frameId: string) => {
  try {
    console.log('🔍 Fetching frame detail for:', frameId);
    
    // Backend endpoint /frames/{filename} chỉ trả về ảnh, không phải JSON
    // Mock data từ frameId để frontend hiển thị được
    const videoIdParts = frameId.split('_');
    const videoId = videoIdParts.slice(0, -1).join('_'); // Bỏ phần số cuối
    
    const mockData = {
      frame_id: frameId,
      video_id: videoId,
      image_url: `${apiClient.defaults.baseURL}/frames/${frameId}`,
      timestamp: "00:00:00" // Có thể tính từ frame number nếu cần
    };
    
    console.log('📡 Mock frame data:', mockData);
    return mockData;
    
  } catch (error) {
    console.error('Error in fetchFrameDetail:', error);
    throw error;
  }
};

export const fetchFramesByVideoId = async (videoId: string): Promise<FrameResult[]> => {
  try {
    console.log('🔍 Fetching all frames for video:', videoId);
    
    const response = await apiClient.get(`/video-frames/${videoId}`);
    console.log('✅ Frames fetched:', response.data);
    
    // Handle response format
    const frames = Array.isArray(response.data) ? response.data : response.data.frames || [];
    return frames;
  } catch (error) {
    console.error('Error in fetchFramesByVideoId:', error);
    throw error;
  }
};
