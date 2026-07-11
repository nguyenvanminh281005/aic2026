import apiClient from './client';

// Language code mapping utilities
const languageCodeMap: Record<string, string> = {
  'en': 'en',
  'vi': 'vi',
  'english': 'en',
  'vietnamese': 'vi',
};

const getBackendLanguageCode = (frontendCode: string): string => {
  return languageCodeMap[frontendCode.toLowerCase()] || frontendCode;
};

interface QueryFramesParams {
  text: string;
  language: string;
  model: string;
  searchMethod: string;
  dualQueryOptions?: {
    searchType: string;
    weightClip: number;
    weightLongclip: number;
  } | null;
  ocrText?: string;
  asrText?: string;
  objectText?: string;
  collectionName?: string; // Add collectionName
}

export const queryFrames = async ({
  text,
  language,
  model,
  searchMethod,
  dualQueryOptions = null,
  ocrText = '',
  asrText = '',
  objectText = '',
  collectionName, // Destructure collectionName
}: QueryFramesParams) => {
  try {
    let endpoint = '/longclip_query'; // default

    if (model === 'fused_query') {
      endpoint = '/fused_query';
    }

    // Convert frontend language code to backend format
    const backendLanguage = getBackendLanguageCode(language);

    let requestBody: any = {
      text,
      language: backendLanguage,
      model,
      search_method: searchMethod
    };

    // Add collectionName if provided
    if (collectionName) {
      requestBody.collection_name = collectionName;
    }

    // Thêm OCR text nếu có
    if (ocrText && ocrText.trim()) {
      requestBody.ocr_text = ocrText.trim();
    }

    // Thêm ASR text nếu có
    if (asrText && asrText.trim()) {
      requestBody.asr_text = asrText.trim();
    }

    // Thêm Object text nếu có
    if (objectText && objectText.trim()) {
      requestBody.object_text = objectText.trim();
    }

    // Thêm options cho dual_query
    if (model === 'dual_query' && dualQueryOptions) {
      requestBody = {
        text,
        search_type: dualQueryOptions.searchType,
        limit: 50,
        weight_clip: dualQueryOptions.weightClip,
        weight_longclip: dualQueryOptions.weightLongclip,
        search_method: searchMethod
      };
      
      // Thêm OCR text cho dual query nếu có
      if (ocrText && ocrText.trim()) {
        requestBody.ocr_text = ocrText.trim();
      }

      // Thêm ASR text cho dual query nếu có
      if (asrText && asrText.trim()) {
        requestBody.asr_text = asrText.trim();
      }

      // Thêm Object text cho dual query nếu có
      if (objectText && objectText.trim()) {
        requestBody.object_text = objectText.trim();
      }
    }

    const response = await apiClient.post(endpoint, requestBody);
    return response.data;
  } catch (error: any) {
    console.error('Error in queryFrames service:', error);
    if (error.response) {
      throw new Error(`Server error: ${error.response.status} - ${error.response.data.detail || 'Unknown error'}`);
    } else if (error.request) {
      throw new Error('No response from server. Please check if the backend is running and accessible.');
    } else {
      throw new Error(`Request setup error: ${error.message}`);
    }
  }
};

interface TemporalSearchParams {
  actions: string[];
  language: string;
  model: string;
}

export const temporalSearch = async ({ actions, language, model }: TemporalSearchParams) => {
  try {
    const backendLanguage = getBackendLanguageCode(language);

    const payload = {
      actions,
      language: backendLanguage,
      model,
      method: 'temporal'
    };

    const response = await apiClient.post('/temporal-search', payload);
    return response.data;
  } catch (error: any) {
    console.error('Error in temporalSearch service:', error);
    if (error.response) {
      throw new Error(`Server error: ${error.response.status} - ${error.response.data.detail || 'Unknown error'}`);
    } else if (error.request) {
      throw new Error('No response from server. Please check if the backend is running and accessible.');
    } else {
      throw new Error(`Request setup error: ${error.message}`);
    }
  }
};
