'use client';

import { Search, Sparkles, ImageIcon } from 'lucide-react';
import SearchQueryBox from './SearchQueryBox';
import ImageUploadArea from './ImageUploadArea';
import FilterPanel from './FilterPanel';
import SearchModeToggle from './SearchModeToggle';
import Button from '@/components/ui/Button';

interface CenteredSearchBoxProps {
  query: string;
  ocr: string;
  asr: string;
  imageUrl: string;
  isAutoMode: boolean;
  onQueryChange: (value: string) => void;
  onOcrChange: (value: string) => void;
  onAsrChange: (value: string) => void;
  onImageUrlChange: (value: string) => void;
  onAutoModeChange: (value: boolean) => void;
  onImageSelect: (file: File) => void;
  onImageClear: () => void;
  onManualSearch?: () => void;
  dataset: string; // Add dataset
  onDatasetChange: (value: string) => void; // Add onDatasetChange
}

export default function CenteredSearchBox({
  query,
  ocr,
  asr,
  imageUrl,
  isAutoMode,
  onQueryChange,
  onOcrChange,
  onAsrChange,
  onImageUrlChange,
  onAutoModeChange,
  onImageSelect,
  onImageClear,
  onManualSearch,
  dataset, // Destructure dataset
  onDatasetChange, // Destructure onDatasetChange
}: CenteredSearchBoxProps) {
  return (
    <div className="min-h-screen flex items-center justify-center bg-gradient-to-br from-blue-50 via-white to-purple-50 px-4 animate-fadeIn">
      <div className="w-full max-w-4xl">
        {/* Header với Icon */}
        <div className="text-center mb-8 animate-slideDown">
          <div className="inline-flex items-center justify-center w-20 h-20 mb-4 rounded-full bg-gradient-to-r from-blue-500 to-purple-600 shadow-lg hover:shadow-xl transition-shadow duration-300 hover:scale-110 transform transition-transform">
            <Search className="w-10 h-10 text-white" />
          </div>
          <h1 className="text-4xl font-bold text-gray-900 mb-2 flex items-center justify-center gap-2">
            Tìm kiếm Hình ảnh
            <Sparkles className="w-8 h-8 text-yellow-500 animate-pulse" />
          </h1>
          <p className="text-lg text-gray-600">
            Tìm kiếm bằng văn bản, hình ảnh, hoặc các bộ lọc nâng cao
          </p>
        </div>

        {/* Search Mode Toggle and Dataset Selection */}
        <div className="flex justify-center flex-col sm:flex-row gap-4 mb-6 animate-slideUp" style={{ animationDelay: '100ms' }}>
          <SearchModeToggle
            isAutoMode={isAutoMode}
            onChange={onAutoModeChange}
          />
          {/* Dataset Selection */}
          <div className="flex flex-col justify-center">
            <label htmlFor="dataset-select" className="sr-only">
              Chọn Dataset
            </label>
            <select
              id="dataset-select"
              value={dataset}
              onChange={(e) => onDatasetChange(e.target.value)}
              className="block w-full sm:w-auto px-3 py-2 border border-gray-300 rounded-md shadow-sm focus:outline-none focus:ring-blue-500 focus:border-blue-500 sm:text-sm text-gray-700 bg-white"
            >
              <option value="video">Video Frames</option>
              <option value="flickr30k">Flickr30k Images</option>
            </select>
          </div>
        </div>

        {/* Main Search Card */}
        <div className="bg-white rounded-2xl shadow-xl border border-gray-200 overflow-hidden hover:shadow-2xl transition-shadow duration-300 animate-slideUp" style={{ animationDelay: '200ms' }}>
          <div className="p-8 space-y-6">
            {/* Main Query */}
            <div className="transform transition-all hover:translate-x-1">
              <label className="block mb-3 text-sm font-semibold text-gray-700 flex items-center gap-2">
                <Search className="w-4 h-4" />
                Truy vấn chính
              </label>
              <SearchQueryBox
                value={query}
                onChange={onQueryChange}
                onSubmit={onManualSearch}
              />
            </div>

            {/* Image Upload */}
            <div className="transform transition-all hover:translate-x-1">
              <label className="block mb-3 text-sm font-semibold text-gray-700 flex items-center gap-2">
                <ImageIcon className="w-4 h-4" />
                Tìm bằng ảnh
              </label>
              <ImageUploadArea
                onImageSelect={onImageSelect}
                onImageClear={onImageClear}
              />
            </div>

            {/* Advanced Filters */}
            <div className="pt-4 border-t border-gray-200 transform transition-all hover:translate-x-1">
              <FilterPanel
                ocr={ocr}
                asr={asr}
                imageUrl={imageUrl}
                onOcrChange={onOcrChange}
                onAsrChange={onAsrChange}
                onImageUrlChange={onImageUrlChange}
              />
            </div>

            {/* Manual Search Button - chỉ hiện khi ở manual mode */}
            {!isAutoMode && onManualSearch && (
              <div className="pt-4">
                <Button
                  onClick={onManualSearch}
                  className="w-full bg-gradient-to-r from-blue-600 to-purple-600 hover:from-blue-700 hover:to-purple-700 text-white font-semibold py-3 rounded-lg shadow-md transition-all duration-200 transform hover:scale-[1.02] active:scale-[0.98] flex items-center justify-center gap-2"
                >
                  <Search className="w-5 h-5" />
                  Tìm kiếm
                </Button>
              </div>
            )}
          </div>

          {/* Footer Hint */}
          <div className="bg-gradient-to-r from-blue-50 to-purple-50 px-8 py-4 border-t border-gray-200">
            <p className="text-sm text-gray-600 text-center">
              {isAutoMode ? (
                <>💡 Chế độ tự động: Kết quả sẽ tự động cập nhật khi bạn nhập</>
              ) : (
                <>💡 Chế độ thủ công: Nhấn nút &quot;Tìm kiếm&quot; để xem kết quả</>
              )}
            </p>
          </div>
        </div>
      </div>

      {/* Add CSS animations */}
      <style jsx>{`
        @keyframes fadeIn {
          from {
            opacity: 0;
          }
          to {
            opacity: 1;
          }
        }
        
        @keyframes slideDown {
          from {
            opacity: 0;
            transform: translateY(-20px);
          }
          to {
            opacity: 1;
            transform: translateY(0);
          }
        }
        
        @keyframes slideUp {
          from {
            opacity: 0;
            transform: translateY(20px);
          }
          to {
            opacity: 1;
            transform: translateY(0);
          }
        }
        
        .animate-fadeIn {
          animation: fadeIn 0.5s ease-out;
        }
        
        .animate-slideDown {
          animation: slideDown 0.6s ease-out;
        }
        
        .animate-slideUp {
          animation: slideUp 0.6s ease-out;
          animation-fill-mode: both;
        }
      `}</style>
    </div>
  );
}
