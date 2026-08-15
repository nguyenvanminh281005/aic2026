'use client';

import TextInput from '@/components/ui/TextInput';

interface FilterPanelProps {
  ocr: string;
  asr: string;
  imageUrl: string;
  model: string;
  onOcrChange: (value: string) => void;
  onAsrChange: (value: string) => void;
  onImageUrlChange: (value: string) => void;
  onModelChange: (value: string) => void;
  onSubmit?: () => void;
}

export default function FilterPanel({
  ocr,
  asr,
  imageUrl,
  model,
  onOcrChange,
  onAsrChange,
  onImageUrlChange,
  onModelChange,
  onSubmit,
}: FilterPanelProps) {

  const handleKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (e.key === 'Enter' && onSubmit) {
      e.preventDefault();
      onSubmit();
    }
  };

  return (
    <div className="space-y-4">
      <div>
        <h3 className="mb-3 text-sm font-semibold text-gray-900">Bộ lọc nâng cao</h3>
      </div>
      
      <div>
        <label className="block mb-2 text-sm font-medium text-gray-700">Mô hình Vector (AI)</label>
        <div className="flex bg-gray-100 p-1 rounded-lg shadow-inner">
          <button
            onClick={() => onModelChange('siglip')}
            className={`flex-1 py-1.5 text-sm font-medium rounded-md transition-all duration-200 ${
              model === 'siglip' ? 'bg-white shadow text-blue-600' : 'text-gray-500 hover:text-gray-700'
            }`}
          >
            SigLIP
          </button>
          <button
            onClick={() => onModelChange('qwen')}
            className={`flex-1 py-1.5 text-sm font-medium rounded-md transition-all duration-200 ${
              model === 'qwen' ? 'bg-white shadow text-purple-600' : 'text-gray-500 hover:text-gray-700'
            }`}
          >
            Qwen (VL-2B)
          </button>
        </div>
      </div>
      
      <TextInput
        label="OCR"
        value={ocr}
        onChange={(e) => onOcrChange(e.target.value)}
        onKeyDown={handleKeyDown}
        placeholder="Nhập văn bản xuất hiện trong video..."
        tabIndex={2}
      />
      
      <TextInput
        label="ASR"
        value={asr}
        onChange={(e) => onAsrChange(e.target.value)}
        onKeyDown={handleKeyDown}
        placeholder="Nhập nội dung âm thanh..."
        tabIndex={3}
      />
      
      <TextInput
        label="URL ảnh"
        value={imageUrl}
        onChange={(e) => onImageUrlChange(e.target.value)}
        onKeyDown={handleKeyDown}
        placeholder="https://example.com/image.jpg"
        type="url"
        tabIndex={4}
      />
    </div>
  );
}
