'use client';

import { Zap, Hand } from 'lucide-react';

interface SearchModeToggleProps {
  isAutoMode: boolean;
  onChange: (isAuto: boolean) => void;
}

export default function SearchModeToggle({ isAutoMode, onChange }: SearchModeToggleProps) {
  return (
    <div className="flex items-center gap-3 p-3 bg-white border border-gray-200 rounded-lg shadow-sm hover:shadow-md transition-all duration-200">
      <span className="text-sm font-medium text-gray-700">
        Chế độ:
      </span>
      <button
        onClick={() => onChange(!isAutoMode)}
        className={`relative inline-flex h-6 w-11 items-center rounded-full transition-all duration-300 focus:outline-none focus:ring-2 focus:ring-blue-500 focus:ring-offset-2 ${
          isAutoMode ? 'bg-blue-600' : 'bg-gray-300'
        }`}
        title={isAutoMode ? 'Chuyển sang chế độ thủ công' : 'Chuyển sang chế độ tự động'}
      >
        <span
          className={`inline-block h-4 w-4 transform rounded-full bg-white transition-transform duration-300 ${
            isAutoMode ? 'translate-x-6' : 'translate-x-1'
          }`}
        />
      </button>
      <div className="flex items-center gap-2">
        {isAutoMode ? (
          <>
            <Zap className="w-4 h-4 text-blue-600" />
            <span className="text-sm font-semibold text-blue-600">Tự động</span>
          </>
        ) : (
          <>
            <Hand className="w-4 h-4 text-gray-600" />
            <span className="text-sm font-semibold text-gray-600">Thủ công</span>
          </>
        )}
      </div>
    </div>
  );
}
