'use client';

import { Search, Sparkles, ImageIcon } from 'lucide-react';
import SearchQueryBox from './SearchQueryBox';
import ImageUploadArea from './ImageUploadArea';
import FilterPanel from './FilterPanel';
import Button from '@/components/ui/Button';

interface CenteredSearchBoxProps {
  query: string;
  ocr: string;
  asr: string;
  imageUrl: string;
  model: string;
  onQueryChange: (value: string) => void;
  onOcrChange: (value: string) => void;
  onAsrChange: (value: string) => void;
  onImageUrlChange: (value: string) => void;
  onModelChange: (value: string) => void;
  onImageSelect: (file: File) => void;
  onImageClear: () => void;
  onManualSearch?: () => void;
}

export default function CenteredSearchBox({
  query,
  ocr,
  asr,
  imageUrl,
  model,
  onQueryChange,
  onOcrChange,
  onAsrChange,
  onImageUrlChange,
  onModelChange,
  onImageSelect,
  onImageClear,
  onManualSearch,
}: CenteredSearchBoxProps) {
  return (
    <div className="flex min-h-full items-start justify-center bg-gradient-to-br from-blue-50 via-white to-purple-50 px-4 py-8 animate-fadeIn xl:items-center">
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
                model={model}
                onOcrChange={onOcrChange}
                onAsrChange={onAsrChange}
                onImageUrlChange={onImageUrlChange}
                onModelChange={onModelChange}
                onSubmit={onManualSearch}
              />
            </div>

            {/* Search Button */}
            {onManualSearch && (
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
              💡 Nhập từ khóa và nhấn Enter hoặc nút &quot;Tìm kiếm&quot; để xem kết quả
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
