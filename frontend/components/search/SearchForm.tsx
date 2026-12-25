"use client";

import { FormEvent, KeyboardEvent } from "react";
import { ChevronDown, Search } from "lucide-react";
import Button from "@/components/ui/Button";
import { Input, Textarea } from "@/components/ui/Field";
import { useAsync } from "@/hooks/useAsync";
import { getTextFilters, TextQuery } from "@/lib/api";
import ImageDropzone from "./ImageDropzone";

interface SearchFormProps {
  values: TextQuery;
  image: File | null;
  isLoading: boolean;
  onChange: (patch: Partial<TextQuery>) => void;
  onImageChange: (file: File | null) => void;
  onSubmit: () => void;
}

const TEXT_FILTERS = [
  { key: "ocr", label: "Chữ trong hình (OCR)", placeholder: "Văn bản xuất hiện trong video" },
  { key: "asr", label: "Lời thoại (ASR)", placeholder: "Nội dung âm thanh" },
] as const;

export default function SearchForm({ values, image, isLoading, onChange, onImageChange, onSubmit }: SearchFormProps) {
  const { data: available } = useAsync("text-filters", getTextFilters);
  // Saved filters must stay editable even if the current index has no text.
  const filters = TEXT_FILTERS.filter(({ key }) => available?.[key] || values[key].trim());
  const activeFilters = TEXT_FILTERS.filter(({ key }) => values[key].trim()).length;
  const length = Array.from(values.query).length;
  const tooLong = length > 1000;
  const canSearch = !tooLong && Boolean(image || values.query.trim() || activeFilters);

  const handleSubmit = (event: FormEvent) => {
    event.preventDefault();
    if (canSearch && !isLoading) onSubmit();
  };

  const submitOnEnter = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();
      event.currentTarget.form?.requestSubmit();
    }
  };

  return (
    <form onSubmit={handleSubmit} className="space-y-4">
      <Textarea
        label="Mô tả khung cảnh"
        value={values.query}
        error={tooLong ? `Mô tả có ${length} ký tự. Vui lòng rút gọn còn tối đa 1.000 ký tự.` : null}
        onChange={(event) => onChange({ query: event.target.value })}
        onKeyDown={submitOnEnter}
        rows={2}
        placeholder="a man riding a bicycle on a flooded street"
        hint={length > 500
          ? `${length}/1.000 ký tự. Mô tả dài sẽ được chia thành các đoạn nhỏ để tìm kiếm.`
          : "Gõ tiếng Việt (có dấu hoặc không) hay tiếng Anh. Enter để tìm, Shift+Enter để xuống dòng."}
      />
      <ImageDropzone file={image} onChange={onImageChange} />

      {filters.length > 0 && (
        <details className="group rounded-lg border border-line">
          <summary className="flex list-none items-center justify-between gap-2 rounded-lg px-3 py-2.5 text-sm font-medium">
            <span>
              Bộ lọc nâng cao
              {activeFilters > 0 && (
                <span className="ml-2 rounded-full bg-primary-soft px-2 py-0.5 text-xs text-on-primary-soft">
                  {activeFilters}
                </span>
              )}
            </span>
            <ChevronDown className="size-4 transition-transform group-open:rotate-180" aria-hidden="true" />
          </summary>
          <div className="space-y-3 border-t border-line p-3">
            {filters.map(({ key, label, placeholder }) => (
              <Input
                key={key}
                label={label}
                maxLength={200}
                value={values[key]}
                placeholder={placeholder}
                onChange={(event) => onChange({ [key]: event.target.value })}
                hint={available && !available[key] ? "Index hiện chưa có dữ liệu cho bộ lọc này." : undefined}
              />
            ))}
          </div>
        </details>
      )}
      <Button type="submit" size="lg" loading={isLoading} disabled={!canSearch} className="w-full">
        {!isLoading && <Search className="size-4" aria-hidden="true" />}
        Tìm kiếm
      </Button>
    </form>
  );
}
