"use client";

import { FormEvent } from "react";
import { ChevronDown, Plus, Search, Trash2 } from "lucide-react";
import Button from "@/components/ui/Button";
import { Input, Textarea } from "@/components/ui/Field";
import { TrakeConfig } from "@/types/trake";

export const MIN_EVENTS = 2;
const MAX_EVENTS = 8;

type NumericKey = Exclude<keyof TrakeConfig, "refine">;

const NUMBER_FIELDS: { key: NumericKey; label: string; min: number; max: number; step?: number }[] = [
  { key: "initial_frames_per_event", label: "Frame / sự kiện", min: 20, max: 1000 },
  { key: "candidate_videos", label: "Video ứng viên", min: 1, max: 100 },
  { key: "top_videos", label: "Video xếp hạng", min: 1, max: 12 },
  { key: "lambda_per_second", label: "Lambda / giây", min: 0, max: 1, step: 0.0001 },
  { key: "refine_window_seconds", label: "Cửa sổ (giây)", min: 0.5, max: 20, step: 0.5 },
  { key: "coarse_stride", label: "Bước frame thô", min: 1, max: 30 },
  { key: "refine_radius_frames", label: "Bán kính tinh chỉnh", min: 1, max: 100 },
  { key: "candidates_per_event", label: "Ứng viên / sự kiện", min: 1, max: 20 },
  { key: "min_candidate_gap", label: "Khoảng cách tối thiểu", min: 1, max: 100 },
  { key: "max_answers", label: "Số đáp án", min: 1, max: 100 },
];

interface TrakeFormProps {
  events: string[];
  config: TrakeConfig;
  isLoading: boolean;
  onEventsChange: (events: string[]) => void;
  onConfigChange: (patch: Partial<TrakeConfig>) => void;
  onSubmit: () => void;
}

export default function TrakeForm({ events, config, isLoading, onEventsChange, onConfigChange, onSubmit }: TrakeFormProps) {
  const canSearch = events.filter((event) => event.trim()).length >= MIN_EVENTS;

  const handleSubmit = (event: FormEvent) => {
    event.preventDefault();
    if (canSearch && !isLoading) onSubmit();
  };

  return (
    <form onSubmit={handleSubmit} className="space-y-3">
      <ol className="space-y-3">
        {events.map((value, index) => (
          <li key={index} className="flex items-start gap-1">
            <div className="min-w-0 flex-1">
              <Textarea
                label={`Sự kiện ${index + 1}`}
                value={value}
                rows={2}
                placeholder="Mô tả điều xảy ra ở bước này"
                onChange={(input) => onEventsChange(events.map((item, i) => (i === index ? input.target.value : item)))}
              />
            </div>
            <Button
              variant="danger"
              size="icon"
              className="mt-7"
              disabled={events.length <= MIN_EVENTS}
              onClick={() => onEventsChange(events.filter((_, i) => i !== index))}
              aria-label={`Xóa sự kiện ${index + 1}`}
            >
              <Trash2 className="size-4" aria-hidden="true" />
            </Button>
          </li>
        ))}
      </ol>

      <Button
        variant="secondary"
        className="w-full border-dashed"
        disabled={events.length >= MAX_EVENTS}
        onClick={() => onEventsChange([...events, ""])}
      >
        <Plus className="size-4" aria-hidden="true" />
        Thêm sự kiện
      </Button>

      <details className="group rounded-lg border border-line">
        <summary className="flex list-none items-center justify-between rounded-lg px-3 py-2.5 text-sm font-medium">
          Tùy chỉnh thuật toán
          <ChevronDown className="size-4 transition-transform group-open:rotate-180" aria-hidden="true" />
        </summary>
        <div className="space-y-3 border-t border-line p-3">
          <div className="grid grid-cols-2 items-end gap-3">
            {NUMBER_FIELDS.map(({ key, ...field }) => (
              <Input
                key={key}
                type="number"
                {...field}
                value={config[key]}
                onChange={(event) => onConfigChange({ [key]: Number(event.target.value) })}
              />
            ))}
          </div>
          <label className="flex cursor-pointer items-center justify-between gap-3 text-sm font-medium">
            <span>
              Tinh chỉnh frame từ video
              <span className="block text-xs font-normal text-fg-muted">Chính xác tới từng frame, chậm hơn nhiều (~1 phút).</span>
            </span>
            <input
              type="checkbox"
              checked={config.refine}
              onChange={(event) => onConfigChange({ refine: event.target.checked })}
              className="size-5 accent-primary"
            />
          </label>
        </div>
      </details>

      <Button type="submit" size="lg" className="w-full" loading={isLoading} disabled={!canSearch}>
        {!isLoading && <Search className="size-4" aria-hidden="true" />}
        Tìm chuỗi sự kiện
      </Button>
      {!canSearch && <p className="text-center text-xs text-fg-muted">Nhập ít nhất {MIN_EVENTS} sự kiện để tìm.</p>}
    </form>
  );
}
