import apiClient from './client';

export const submitRelevant = async (frameId: string, videoId: string, queryText: string) => {
  try {
    const response = await apiClient.post('/submit-relevant', {
      frame_id: frameId,
      video_id: videoId, 
      query_text: queryText,
      is_relevant: true
    });
    console.log("✅ Frame submitted as relevant:", response.data);
    return response.data;
  } catch (error) {
    console.error("❌ Failed to submit relevance:", error);
    throw error;
  }
};

export const submitTop50 = async (text: string) => {
  try {
    const response = await apiClient.post('/submit', { text });
    return response.data;
  } catch (error) {
    console.error('Error in submitTop50 service:', error);
    throw error;
  }
};
