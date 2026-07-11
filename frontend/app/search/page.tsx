'use client';

import { useState, useEffect, useRef } from 'react';
import SearchQueryBox from '@/components/search/SearchQueryBox';
import FilterPanel from '@/components/search/FilterPanel';
import ImageUploadArea from '@/components/search/ImageUploadArea';
import SearchResult from '@/components/search/SearchResult';
import CenteredSearchBox from '@/components/search/CenteredSearchBox';
import SearchModeToggle from '@/components/search/SearchModeToggle';
import Card from '@/components/ui/Card';
import { FrameResult, Flickr30kImageResult } from '@/types/search';
import { queryFrames, findSimilarImagesByUrl, findSimilarImagesByUpload } from '@/lib/api';
import { saveLastSearch, loadLastSearch, saveSearchMode, loadSearchMode, loadLastDataset, saveLastDataset } from '@/lib/searchHistory';

// Configurable debounce delay (in milliseconds) tự động search sau bao nhiêu ms
const DEBOUNCE_DELAY = 400; // 0.4 seconds

export default function SearchPage() {
  const [query, setQuery] = useState('');
  const [ocr, setOcr] = useState('');
  const [asr, setAsr] = useState('');
  const [imageUrl, setImageUrl] = useState('');
  const [uploadedImage, setUploadedImage] = useState<File | null>(null);
  
  const [results, setResults] = useState<FrameResult[] | Flickr30kImageResult[]>([]);
  const [isLoading, setIsLoading] = useState(false);
  const [hasSearched, setHasSearched] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [isAutoMode, setIsAutoMode] = useState(() => loadSearchMode()); // Load từ localStorage
  const [dataset, setDataset] = useState(() => loadLastDataset()); // Load dataset từ localStorage

  // Debounce timer ref
  const debounceTimerRef = useRef<NodeJS.Timeout | null>(null);
  const isInitialMountRef = useRef(true);

  // Save search mode và dataset khi thay đổi
  useEffect(() => {
    saveSearchMode(isAutoMode);
  }, [isAutoMode]);

  useEffect(() => {
    saveLastDataset(dataset);
    // Trigger a search if in auto mode when dataset changes
    if (isAutoMode && (query.trim() || ocr.trim() || asr.trim() || imageUrl.trim() || uploadedImage)) {
      performSearch(query, ocr, asr, imageUrl, uploadedImage, dataset);
    }
  }, [dataset, isAutoMode]);

  // Load last search on mount and auto search
  useEffect(() => {
    const lastSearch = loadLastSearch();
    if (lastSearch) {
      console.log('🔄 Loading last search:', lastSearch);
      setQuery(lastSearch.query || '');
      setOcr(lastSearch.ocr || '');
      setAsr(lastSearch.asr || '');
      setImageUrl(lastSearch.imageUrl || '');
      setDataset(lastSearch.dataset || 'video'); // Load dataset

      // Auto search after loading
      setTimeout(() => {
        performSearch(lastSearch.query || '', lastSearch.ocr || '', lastSearch.asr || '', lastSearch.imageUrl || '', null, lastSearch.dataset || 'video');
      }, 300);
    }
  }, []);

  // Auto-search with debounce when text inputs change
  useEffect(() => {
    // Skip on initial mount
    if (isInitialMountRef.current) {
      isInitialMountRef.current = false;
      return;
    }

    // Only auto-search if auto mode is enabled
    if (!isAutoMode) {
      return;
    }

    // Clear existing timer
    if (debounceTimerRef.current) {
      clearTimeout(debounceTimerRef.current);
    }

    // Only trigger auto-search if at least one field has text
    const hasInput = query.trim() || ocr.trim() || asr.trim() || imageUrl.trim();
    
    if (hasInput) {
      console.log(`⏱️ Debouncing search... (${DEBOUNCE_DELAY}ms)`);
      
      // Set new timer
      debounceTimerRef.current = setTimeout(() => {
        console.log('🚀 Auto-triggering search...');
        performSearch(query, ocr, asr, imageUrl, uploadedImage, dataset);
      }, DEBOUNCE_DELAY);
    } else {
      // Clear results if all inputs are empty
      setResults([]);
      setHasSearched(false);
      setError(null);
    }

    // Cleanup on unmount
    return () => {
      if (debounceTimerRef.current) {
        clearTimeout(debounceTimerRef.current);
      }
    };
  }, [query, ocr, asr, imageUrl, isAutoMode, uploadedImage, dataset]); // Trigger when any text input changes or mode/dataset changes

  const performSearch = async (
    searchQuery: string,
    searchOcr: string,
    searchAsr: string,
    searchImageUrl: string,
    searchUploadedImage: File | null,
    currentDataset: string
  ) => {
    // Validate có ít nhất một input
    if (!searchQuery.trim() && !searchImageUrl.trim() && !searchUploadedImage && !searchOcr.trim() && !searchAsr.trim()) {
      // Don't show error for auto-search, just return silently
      return;
    }

    // Lưu vào lịch sử
    saveLastSearch({
      query: searchQuery.trim(),
      ocr: searchOcr.trim(),
      asr: searchAsr.trim(),
      imageUrl: searchImageUrl.trim(),
      dataset: currentDataset,
    });

    console.log('🔍 Starting search with params:', {
      query: searchQuery.trim(),
      ocr: searchOcr.trim(),
      asr: searchAsr.trim(),
      imageUrl: searchImageUrl.trim(),
      uploadedImage: searchUploadedImage?.name,
      dataset: currentDataset,
    });

    setIsLoading(true);
    setHasSearched(true);
    setError(null);
    
    try {
      let apiResults: any[] = [];
      let resultTypeForDisplay: 'video' | 'frame' | 'flickr30k' = 'frame'; // Default for frame results

      // Determine collection name based on dataset
      const collectionName = currentDataset === 'flickr30k' ? 'image_retrieval_longclip_flickr30k' : undefined;

      // Search bằng text query
      if (searchQuery.trim() || searchOcr.trim() || searchAsr.trim()) {
        console.log('📡 Calling queryFrames API...');
        const response = await queryFrames({
          text: searchQuery.trim(),
          language: 'vi', // Default language, có thể thêm selector
          model: 'longclip', // Default model, có thể thêm selector
          searchMethod: 'similarity', // Default method
          ocrText: searchOcr.trim(),
          asrText: searchAsr.trim(),
          objectText: '', // Có thể thêm sau
          collectionName: collectionName,
        });

        console.log('✅ queryFrames response:', response);
        if (response.results) {
          apiResults = [...apiResults, ...response.results];
        } else if (Array.isArray(response)) {
          // Backend có thể trả về array trực tiếp
          apiResults = [...apiResults, ...response];
        }
        resultTypeForDisplay = currentDataset === 'flickr30k' ? 'flickr30k' : 'frame';
      }

      // Search bằng image URL
      if (searchImageUrl.trim()) {
        console.log('📡 Calling findSimilarImagesByUrl API...');
        const imageResponse = await findSimilarImagesByUrl(searchImageUrl.trim(), 50, currentDataset);
        console.log('✅ findSimilarImagesByUrl response:', imageResponse);
        if (imageResponse.results) {
          apiResults = [...apiResults, ...imageResponse.results];
        } else if (Array.isArray(imageResponse)) {
          apiResults = [...apiResults, ...imageResponse];
        }
        resultTypeForDisplay = currentDataset === 'flickr30k' ? 'flickr30k' : 'frame';
      }

      // Search bằng uploaded image
      if (searchUploadedImage) {
        console.log('📡 Calling findSimilarImagesByUpload API...');
        const uploadResponse = await findSimilarImagesByUpload(searchUploadedImage, 100, currentDataset);
        console.log('✅ findSimilarImagesByUpload response:', uploadResponse);
        if (uploadResponse.results) {
          apiResults = [...apiResults, ...uploadResponse.results];
        } else if (Array.isArray(uploadResponse)) {
          apiResults = [...apiResults, ...uploadResponse];
        }
        resultTypeForDisplay = currentDataset === 'flickr30k' ? 'flickr30k' : 'frame';
      }

      // Backend trả về FrameResult[] hoặc Flickr30kImageResult[], không cần transform
      console.log('📊 Total API Results:', apiResults.length);
      console.log('📊 First 3 results:', apiResults.slice(0, 3));
      setResults(apiResults);
      // set resultType for SearchResult component
      // This will be handled by dataset prop directly in SearchResult
    } catch (err: any) {
      console.error('❌ Search error:', err);
      console.error('Error details:', {
        message: err.message,
        response: err.response?.data,
        status: err.response?.status
      });
      setError(err.message || 'Có lỗi xảy ra khi tìm kiếm');
      setResults([]);
    } finally {
      setIsLoading(false);
      console.log('✅ Search completed');
    }
  };

  const handleImageSelect = async (file: File) => {
    setUploadedImage(file);
    
    // Only auto search if auto mode is enabled
    if (!isAutoMode) {
      return;
    }
    
    // Auto search when image is selected
    console.log('🔍 Auto-searching with uploaded image:', file.name);
    setIsLoading(true);
    setHasSearched(true);
    setError(null);
    
    try {
      console.log('📡 Calling findSimilarImagesByUpload API...');
      const uploadResponse = await findSimilarImagesByUpload(file, 100, dataset);
      console.log('✅ findSimilarImagesByUpload response:', uploadResponse);
      
      const apiResults = Array.isArray(uploadResponse) 
        ? uploadResponse 
        : uploadResponse.results || [];
      
      console.log('📊 Total API Results:', apiResults.length);
      console.log('📊 First 3 results:', apiResults.slice(0, 3));
      setResults(apiResults);
    } catch (err: any) {
      console.error('❌ Image search error:', err);
      console.error('Error details:', {
        message: err.message,
        response: err.response?.data,
        status: err.response?.status
      });
      setError(err.message || 'Có lỗi xảy ra khi tìm kiếm bằng ảnh');
      setResults([]);
    } finally {
      setIsLoading(false);
      console.log('✅ Image search completed');
    }
  };

  const handleImageClear = () => {
    setUploadedImage(null);
  };

  const handleManualSearch = () => {
    console.log('🔍 Manual search triggered');
    performSearch(query, ocr, asr, imageUrl, uploadedImage, dataset);
  };

  // Determine if we should show centered layout (no search results yet)
  const showCenteredLayout = !hasSearched && results.length === 0;

  // Centered Layout - Hiển thị khi chưa có kết quả
  if (showCenteredLayout) {
    return (
      <main className="h-full bg-gray-50">
        <CenteredSearchBox
          query={query}
          ocr={ocr}
          asr={asr}
          imageUrl={imageUrl}
          isAutoMode={isAutoMode}
          onQueryChange={setQuery}
          onOcrChange={setOcr}
          onAsrChange={setAsr}
          onImageUrlChange={setImageUrl}
          onAutoModeChange={setIsAutoMode}
          onImageSelect={handleImageSelect}
          onImageClear={handleImageClear}
          onManualSearch={handleManualSearch}
          dataset={dataset} // Pass dataset
          onDatasetChange={setDataset} // Pass dataset setter
        />
      </main>
    );
  }

  // Sidebar Layout - Hiển thị khi có kết quả hoặc đang search
  return (
    <main className="h-full bg-gray-50 overflow-hidden">
      <div className="h-full px-4 sm:px-6 lg:px-8 py-4">
        <div className="grid grid-cols-1 lg:grid-cols-5 gap-4 h-full">
          {/* Sidebar - Filter Area */}
          <aside className="lg:col-span-1 h-full overflow-y-auto">
            <Card className="p-4 h-full flex flex-col">
              <h2 className="mb-4 text-lg font-bold text-gray-900">Tìm kiếm</h2>
              
              {/* Search Mode Toggle */}
              <div className="mb-4">
                <SearchModeToggle
                  isAutoMode={isAutoMode}
                  onChange={setIsAutoMode}
                />
              </div>

              {/* Dataset Selection */}
              <div className="mb-4">
                <label htmlFor="dataset-select" className="block mb-2 text-sm font-medium text-gray-700">
                  Chọn Dataset
                </label>
                <select
                  id="dataset-select"
                  value={dataset}
                  onChange={(e) => setDataset(e.target.value)}
                  className="block w-full px-3 py-2 border border-gray-300 rounded-md shadow-sm focus:outline-none focus:ring-blue-500 focus:border-blue-500 sm:text-sm text-gray-900 bg-white"
                >
                  <option value="video">Video Frames</option>
                  <option value="flickr30k">Flickr30k Images</option>
                </select>
              </div>
              
              <div className="space-y-4 flex-1 overflow-y-auto">
                {/* Main Search Query */}
                <div>
                  <label className="block mb-2 text-sm font-medium text-gray-700">
                    Truy vấn chính
                  </label>
                  <SearchQueryBox
                    value={query}
                    onChange={setQuery}
                    onSubmit={handleManualSearch}
                  />
                </div>

                {/* Image Upload */}
                <div>
                  <label className="block mb-2 text-sm font-medium text-gray-700">
                    Tìm bằng ảnh
                  </label>
                  <ImageUploadArea
                    onImageSelect={handleImageSelect}
                    onImageClear={handleImageClear}
                  />
                </div>

                {/* Advanced Filters */}
                <FilterPanel
                  ocr={ocr}
                  asr={asr}
                  imageUrl={imageUrl}
                  onOcrChange={setOcr}
                  onAsrChange={setAsr}
                  onImageUrlChange={setImageUrl}
                />

                {/* Manual Search Button - chỉ hiện khi ở manual mode */}
                {!isAutoMode && (
                  <button
                    onClick={handleManualSearch}
                    className="w-full mt-4 bg-blue-600 hover:bg-blue-700 text-white font-semibold py-2 px-4 rounded-lg shadow-md transition-colors"
                  >
                    Tìm kiếm
                  </button>
                )}
              </div>
            </Card>
          </aside>

          {/* Main Content - Search Results */}
          <section className="lg:col-span-4 h-full overflow-y-auto">
            {error && (
              <div className="mb-4 p-4 bg-red-50 border border-red-200 rounded-md">
                <p className="text-sm text-red-600">{error}</p>
              </div>
            )}
            <SearchResult
              results={results}
              isLoading={isLoading}
              isEmpty={!hasSearched}
              dataset={dataset}
              resultType={dataset === 'flickr30k' ? 'flickr30k' : 'frame'} // Dynamically set resultType
            />
          </section>
        </div>
      </div>
    </main>
  );
}

