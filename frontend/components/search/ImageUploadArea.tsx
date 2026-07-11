'use client';

import { useState, useRef, DragEvent, ClipboardEvent } from 'react';
import { Upload, X, Image as ImageIcon } from 'lucide-react';
import Card from '@/components/ui/Card';

interface ImageUploadAreaProps {
  onImageSelect: (file: File) => void;
  onImageClear: () => void;
  autoSearch?: boolean;
}

export default function ImageUploadArea({ 
  onImageSelect, 
  onImageClear,
  autoSearch = false 
}: ImageUploadAreaProps) {
  const [preview, setPreview] = useState<string | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const handleFile = (file: File) => {
    if (file && file.type.startsWith('image/')) {
      const reader = new FileReader();
      reader.onload = (e) => {
        setPreview(e.target?.result as string);
      };
      reader.readAsDataURL(file);
      onImageSelect(file);
    }
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    
    const file = e.dataTransfer.files[0];
    handleFile(file);
  };

  const handleDragOver = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(true);
  };

  const handleDragLeave = () => {
    setIsDragging(false);
  };

  const handlePaste = (e: ClipboardEvent<HTMLDivElement>) => {
    const items = e.clipboardData.items;
    for (let i = 0; i < items.length; i++) {
      if (items[i].type.startsWith('image/')) {
        const file = items[i].getAsFile();
        if (file) {
          handleFile(file);
        }
      }
    }
  };

  const handleFileSelect = () => {
    fileInputRef.current?.click();
  };

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      handleFile(file);
    }
  };

  const handleClear = () => {
    setPreview(null);
    onImageClear();
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  };

  return (
    <Card className="p-4 transition-all duration-200 hover:shadow-md">
      <div
        onDrop={handleDrop}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onPaste={handlePaste}
        tabIndex={-1}
        className={`relative border-2 border-dashed rounded-lg transition-all duration-300 ${
          isDragging ? 'border-blue-500 bg-blue-50 scale-[1.02]' : 'border-gray-300'
        } ${preview ? 'p-2' : 'p-8'}`}
      >
        {preview ? (
          <div className="relative group">
            <img
              src={preview}
              alt="Preview"
              className="w-full h-48 object-contain rounded-md transition-opacity group-hover:opacity-90"
            />
            <button
              onClick={handleClear}
              className="absolute top-2 right-2 p-1 bg-red-600 text-white rounded-full hover:bg-red-700 transition-all hover:scale-110 shadow-lg"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        ) : (
          <div className="text-center">
            <div className="flex justify-center mb-3">
              {isDragging ? (
                <Upload className="w-12 h-12 text-blue-500 animate-bounce" />
              ) : (
                <ImageIcon className="w-12 h-12 text-gray-400 transition-transform hover:scale-110" />
              )}
            </div>
            <p className="mb-2 text-sm text-gray-600">
              Kéo thả ảnh vào đây hoặc{' '}
              <button
                onClick={handleFileSelect}
                className="text-blue-600 hover:underline font-medium"
                tabIndex={-1}
              >
                chọn file
              </button>
            </p>
            <p className="text-xs text-gray-500">
              Hoặc dán ảnh bằng Ctrl+V
            </p>
          </div>
        )}
        
        <input
          ref={fileInputRef}
          type="file"
          accept="image/*"
          onChange={handleFileChange}
          className="hidden"
        />
      </div>
    </Card>
  );
}
