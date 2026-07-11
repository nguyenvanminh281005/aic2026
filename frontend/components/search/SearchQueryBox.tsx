'use client';

import TextArea from '@/components/ui/TextArea';
import { useRef, useEffect } from 'react';

interface SearchQueryBoxProps {
  value: string;
  onChange: (value: string) => void;
  onSubmit?: () => void;
  className?: string;
}

export default function SearchQueryBox({ value, onChange, onSubmit, className }: SearchQueryBoxProps) {
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto';
      textareaRef.current.style.height = textareaRef.current.scrollHeight + 'px';
    }
  }, [value]);

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      if (onSubmit) {
        onSubmit();
      }
    }
  };

  return (
    <div className={`flex gap-x-2 items-start ${className || ''}`}>
      <TextArea
        ref={textareaRef}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        onKeyDown={handleKeyDown}
        placeholder="Nhập câu truy vấn bằng tiếng anh"
        className="flex-1 min-h-[42px] transition-all duration-200 focus:ring-2 focus:ring-blue-500"
        rows={1}
        tabIndex={1}
      />
    </div>
  );
}
