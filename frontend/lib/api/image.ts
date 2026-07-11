import apiClient from './client';

export const fetchSimilarImages = async (imageUrl: string, topK: number = 5, dataset?: string) => {
  try {
    const response = await apiClient.post('/similarity', {
      image_url: imageUrl,
      top_k: topK,
      dataset: dataset,
    });
    return response.data;
  } catch (error) {
    console.error('Error in fetchSimilarImages:', error);
    throw error;
  }
};

export const findSimilarImagesByUrl = async (imageUrl: string, topK: number = 5, dataset?: string) => {
  try {
    const response = await apiClient.post('/similarity-url', {
      image_url: imageUrl,
      top_k: topK,
      dataset: dataset,
    });
    return response.data;
  } catch (error) {
    console.error('Error in findSimilarImagesByUrl:', error);
    throw error;
  }
};

export const findSimilarImagesByUpload = async (file: File, topK: number = 50, dataset?: string) => {
  try {
    const formData = new FormData();
    formData.append('file', file);
    if (dataset) {
      formData.append('dataset', dataset);
    }
    
    const response = await apiClient.post(`/similarity-upload?top_k=${topK}${dataset ? `&dataset=${dataset}` : ''}`, formData, {
      headers: {
        'Content-Type': 'multipart/form-data',
      },
    });
    return response.data;
  } catch (error) {
    console.error('Error in findSimilarImagesByUpload:', error);
    throw error;
  }
};
