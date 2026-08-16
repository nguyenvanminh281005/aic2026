'use client';

import { useState, useEffect, useRef } from 'react';
import SearchQueryBox from '@/components/search/SearchQueryBox';
import FilterPanel from '@/components/search/FilterPanel';
import ImageUploadArea from '@/components/search/ImageUploadArea';
import SearchResult from '@/components/search/SearchResult';
import CenteredSearchBox from '@/components/search/CenteredSearchBox';
import Card from '@/components/ui/Card';
import { FrameResult, Flickr30kImageResult } from '@/types/search';
import { queryFrames, findSimilarImagesByUrl, findSimilarImagesByUpload } from '@/lib/api';
import { saveLastSearch, loadLastSearch } from '@/lib/searchHistory';

export default function SearchPage() {
  const [query, setQuery] = useState('');
  const [ocr, setOcr] = useState('');
  const [asr, setAsr] = useState('');
  const [imageUrl, setImageUrl] = useState('');
  const [model, setModel] = useState('siglip');
  const [uploadedImage, setUploadedImage] = useState<File | null>(null);
  
  const [results, setResults] = useState<FrameResult[] | Flickr30kImageResult[]>([]);
  const [isLoading, setIsLoading] = useState(false);
  const [hasSearched, setHasSearched] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Load last search on mount
  useEffect(() => {
    const lastSearch = loadLastSearch();
    if (lastSearch) {
      console.log('🔄 Loading last search:', lastSearch);
      setQuery(lastSearch.query || '');
      setOcr(lastSearch.ocr || '');
      setAsr(lastSearch.asr || '');
      setImageUrl(lastSearch.imageUrl || '');
    }
  }, []);

  const performSearch = async (
    searchQuery: string,
    searchOcr: string,
    searchAsr: string,
    searchImageUrl: string,
    searchUploadedImage: File | null,
    searchModel: string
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
      dataset: 'video',
    });

    console.log('🔍 Starting search with params:', {
      query: searchQuery.trim(),
      ocr: searchOcr.trim(),
      asr: searchAsr.trim(),
      imageUrl: searchImageUrl.trim(),
      uploadedImage: searchUploadedImage?.name,
      model: searchModel,
      dataset: 'video',
    });

    setIsLoading(true);
    setHasSearched(true);
    setError(null);
    
    try {
      let apiResults: any[] = [];

      // Always use video collection
      const collectionName = undefined;

      // Search bằng text query
      if (searchQuery.trim() || searchOcr.trim() || searchAsr.trim()) {
        console.log('📡 Calling queryFrames API...');
        const response = await queryFrames({
          text: searchQuery.trim(),
          language: 'vi', // Default language, có thể thêm selector
<<<<<<< Updated upstream
          model: 'qwen', // Default model, có thể thêm selector
=======
          model: searchModel, // Default model, có thể thêm selector
>>>>>>> Stashed changes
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
          apiResults = [...apiResults, ...response];
        }
      }

      // Search bằng image URL
      if (searchImageUrl.trim()) {
        console.log('📡 Calling findSimilarImagesByUrl API...');
        const imageResponse = await findSimilarImagesByUrl(searchImageUrl.trim(), 50, 'video', searchModel);
        console.log('✅ findSimilarImagesByUrl response:', imageResponse);
        if (imageResponse.results) {
          apiResults = [...apiResults, ...imageResponse.results];
        } else if (Array.isArray(imageResponse)) {
          apiResults = [...apiResults, ...imageResponse];
        }
      }

      // Search bằng uploaded image
      if (searchUploadedImage) {
        console.log('📡 Calling findSimilarImagesByUpload API...');
        const uploadResponse = await findSimilarImagesByUpload(searchUploadedImage, 100, 'video', searchModel);
        console.log('✅ findSimilarImagesByUpload response:', uploadResponse);
        if (uploadResponse.results) {
          apiResults = [...apiResults, ...uploadResponse.results];
        } else if (Array.isArray(uploadResponse)) {
          apiResults = [...apiResults, ...uploadResponse];
        }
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
  };

  const handleImageClear = () => {
    setUploadedImage(null);
  };

  const handleManualSearch = () => {
    console.log('🔍 Manual search triggered');
    performSearch(query, ocr, asr, imageUrl, uploadedImage, model);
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
          model={model}
          onQueryChange={setQuery}
          onOcrChange={setOcr}
          onAsrChange={setAsr}
          onImageUrlChange={setImageUrl}
          onModelChange={setModel}
          onImageSelect={handleImageSelect}
          onImageClear={handleImageClear}
          onManualSearch={handleManualSearch}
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
                  model={model}
                  onOcrChange={setOcr}
                  onAsrChange={setAsr}
                  onImageUrlChange={setImageUrl}
                  onModelChange={setModel}
                  onSubmit={handleManualSearch}
                />

                {/* Search Button */}
                <button
                  onClick={handleManualSearch}
                  className="w-full mt-4 bg-blue-600 hover:bg-blue-700 text-white font-semibold py-2 px-4 rounded-lg shadow-md transition-colors"
                >
                  Tìm kiếm
                </button>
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
              dataset="video"
              resultType="frame"
            />
          </section>
        </div>
      </div>
    </main>
  );
}
