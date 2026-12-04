/* eslint-disable @next/next/no-img-element -- local object URL preview */
"use client";

import { DragEvent, useEffect, useMemo, useRef, useState } from "react";
import { ImagePlus, X } from "lucide-react";
import Button from "@/components/ui/Button";
import { cn } from "@/lib/utils";

interface ImageDropzoneProps {
  file: File | null;
  onChange: (file: File | null) => void;
}

export default function ImageDropzone({ file, onChange }: ImageDropzoneProps) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [isDragging, setIsDragging] = useState(false);
  const preview = useMemo(() => (file ? URL.createObjectURL(file) : null), [file]);

  useEffect(() => {
    if (!preview) return;
    return () => URL.revokeObjectURL(preview);
  }, [preview]);

  // Accept images pasted anywhere on the page.
  useEffect(() => {
    const handlePaste = (event: ClipboardEvent) => {
      const pasted = [...(event.clipboardData?.files ?? [])].find((item) => item.type.startsWith("image/"));
      if (pasted) onChange(pasted);
    };
    window.addEventListener("paste", handlePaste);
    return () => window.removeEventListener("paste", handlePaste);
  }, [onChange]);

  const handleDrop = (event: DragEvent) => {
    event.preventDefault();
    setIsDragging(false);
    const dropped = event.dataTransfer.files[0];
    if (dropped?.type.startsWith("image/")) onChange(dropped);
  };

  return (
    <div>
      <span className="mb-1.5 block text-sm font-medium">Tìm bằng ảnh</span>
      {preview ? (
        <div className="relative rounded-lg border border-line bg-surface-2 p-2">
          <img src={preview} alt="Ảnh truy vấn đã chọn" className="h-36 w-full object-contain" />
          <Button
            variant="secondary"
            size="icon"
            onClick={() => onChange(null)}
            aria-label="Bỏ ảnh"
            className="absolute right-2 top-2"
          >
            <X className="size-4" aria-hidden="true" />
          </Button>
        </div>
      ) : (
        <button
          type="button"
          onClick={() => inputRef.current?.click()}
          onDrop={handleDrop}
          onDragOver={(event) => {
            event.preventDefault();
            setIsDragging(true);
          }}
          onDragLeave={() => setIsDragging(false)}
          className={cn(
            "flex w-full items-center gap-3 rounded-lg border border-dashed p-3 text-left transition-colors",
            isDragging ? "border-primary bg-primary-soft" : "border-line-strong hover:border-primary hover:bg-surface-2",
          )}
        >
          <ImagePlus className="size-6 shrink-0 text-fg-muted" aria-hidden="true" />
          <span className="text-sm">
            Chọn ảnh hoặc kéo thả vào đây
            <span className="block text-xs text-fg-muted">Có thể dán bằng Ctrl+V</span>
          </span>
        </button>
      )}
      <input
        ref={inputRef}
        type="file"
        accept="image/*"
        hidden
        onChange={(event) => {
          const selected = event.target.files?.[0];
          if (selected) onChange(selected);
          event.target.value = "";
        }}
      />
    </div>
  );
}
