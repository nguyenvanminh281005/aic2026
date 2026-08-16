import apiClient from './client';
import axios from 'axios';
import { TrakeSearchRequest, TrakeSearchResponse } from '@/types/trake';


export const searchTrake = async (
  request: TrakeSearchRequest,
): Promise<TrakeSearchResponse> => {
  try {
    const response = await apiClient.post<TrakeSearchResponse>(
      '/api/v1/trake/search',
      request,
    );
    return response.data;
  } catch (error: unknown) {
    if (axios.isAxiosError(error) && error.response) {
      const detail = error.response.data?.detail || 'Unknown server error';
      throw new Error(`Server error ${error.response.status}: ${detail}`);
    }
    if (axios.isAxiosError(error) && error.request) {
      throw new Error('No response from the backend. Check that the API is running.');
    }
    if (error instanceof Error) {
      throw error;
    }
    throw new Error('Could not start TRAKE search.');
  }
};
