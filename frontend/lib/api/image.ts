import apiClient from './client';

export const fetchSimilarImages = async (imageUrl: string, topK: number = 5, dataset?: string, model: string = 'siglip') => {
  try {
    const response = await apiClient.post('/similarity', {
      image_url: imageUrl,
      top_k: topK,
      dataset: dataset,
      model: model,
    });
    return response.data;
  } catch (error) {
    console.error('Error in fetchSimilarImages:', error);
    throw error;
  }
};

export const findSimilarImagesByUrl = async (imageUrl: string, topK: number = 5, dataset?: string, model: string = 'siglip') => {
  try {
    const response = await apiClient.post('/similarity-url', {
      image_url: imageUrl,
      top_k: topK,
      dataset: dataset,
      model: model,
    });
    return response.data;
  } catch (error) {
    console.error('Error in findSimilarImagesByUrl:', error);
    throw error;
  }
};

export const findSimilarImagesByUpload = async (file: File, topK: number = 50, dataset?: string, model: string = 'siglip') => {
  try {
    const formData = new FormData();
    formData.append('file', file);
    if (dataset) {
      formData.append('dataset', dataset);
    }
    
    // Add model to query params
    const response = await apiClient.post(`/similarity-upload?top_k=${topK}${dataset ? `&dataset=${dataset}` : ''}&model=${model}`, formData, {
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
