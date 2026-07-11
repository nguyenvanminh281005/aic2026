'use client';

import TextInput from '@/components/ui/TextInput';

interface FilterPanelProps {
  ocr: string;
  asr: string;
  imageUrl: string;
  onOcrChange: (value: string) => void;
  onAsrChange: (value: string) => void;
  onImageUrlChange: (value: string) => void;
}

export default function FilterPanel({
  ocr,
  asr,
  imageUrl,
  onOcrChange,
  onAsrChange,
  onImageUrlChange,
}: FilterPanelProps) {
  return (
    <div className="space-y-4">
      <div>
        <h3 className="mb-3 text-sm font-semibold text-gray-900">Bộ lọc nâng cao</h3>
      </div>
      
      <TextInput
        label="OCR"
        value={ocr}
        onChange={(e) => onOcrChange(e.target.value)}
        placeholder="Nhập văn bản xuất hiện trong video..."
        tabIndex={2}
      />
      
      <TextInput
        label="ASR"
        value={asr}
        onChange={(e) => onAsrChange(e.target.value)}
        placeholder="Nhập nội dung âm thanh..."
        tabIndex={3}
      />
      
      <TextInput
        label="URL ảnh"
        value={imageUrl}
        onChange={(e) => onImageUrlChange(e.target.value)}
        placeholder="https://example.com/image.jpg"
        type="url"
        tabIndex={4}
      />
    </div>
  );
}
