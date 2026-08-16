'use client';

import { useMemo, useState } from 'react';
import {
  AlertTriangle,
  ChevronDown,
  Download,
  ListOrdered,
  Plus,
  Search,
  Sparkles,
  Trash2,
} from 'lucide-react';
import TrakeAnswerRow from '@/components/trake/TrakeAnswerRow';
import Card from '@/components/ui/Card';
import LoadingSpinner from '@/components/ui/LoadingSpinner';
import { searchTrake } from '@/lib/api';
import { TrakeSearchRequest, TrakeSearchResponse } from '@/types/trake';


type TrakeConfig = Omit<TrakeSearchRequest, 'events'>;
type UpdateConfig = <K extends keyof TrakeConfig>(key: K, value: TrakeConfig[K]) => void;


const DEFAULT_REQUEST: TrakeConfig = {
  initial_frames_per_event: 300,
  candidate_videos: 24,
  top_videos: 6,
  lambda_per_second: 0.001,
  refine: true,
  refine_window_seconds: 5,
  coarse_stride: 3,
  refine_radius_frames: 12,
  peaks_per_event: 3,
  candidates_per_event: 8,
  min_candidate_gap: 8,
  max_answers: 100,
};


interface NumberFieldProps {
  label: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  onChange: (value: number) => void;
}


function NumberField({ label, value, min, max, step = 1, onChange }: NumberFieldProps) {
  return (
    <label className="block min-w-0">
      <span className="mb-1 block text-xs font-medium text-gray-600">{label}</span>
      <input
        type="number"
        value={value}
        min={min}
        max={max}
        step={step}
        onChange={(event) => onChange(Number(event.target.value))}
        className="h-9 w-full rounded-md border border-gray-300 bg-white px-2 text-sm text-gray-950 outline-none focus:border-blue-500 focus:ring-2 focus:ring-blue-100"
      />
    </label>
  );
}


interface TrakeFormProps {
  events: string[];
  config: TrakeConfig;
  compact?: boolean;
  isLoading: boolean;
  canSearch: boolean;
  onEventChange: (index: number, value: string) => void;
  onEventAdd: () => void;
  onEventRemove: (index: number) => void;
  onConfigChange: UpdateConfig;
  onSearch: () => void;
}


function TrakeForm({
  events,
  config,
  compact = false,
  isLoading,
  canSearch,
  onEventChange,
  onEventAdd,
  onEventRemove,
  onConfigChange,
  onSearch,
}: TrakeFormProps) {
  return (
    <div>
      <div className={compact ? 'space-y-3' : 'grid gap-4 md:grid-cols-2'}>
        {events.map((event, index) => (
          <div key={index} className="flex min-w-0 items-start gap-2">
            <label className="min-w-0 flex-1">
              <span className="mb-2 block text-sm font-semibold text-gray-700">
                Sự kiện {index + 1}
              </span>
              <textarea
                value={event}
                onChange={(input) => onEventChange(index, input.target.value)}
                rows={compact ? 2 : 3}
                placeholder={`Mô tả sự kiện ${index + 1}`}
                className="w-full resize-none rounded-md border border-gray-300 px-3 py-2 text-sm text-gray-950 outline-none transition-shadow placeholder:text-gray-400 focus:border-blue-500 focus:ring-2 focus:ring-blue-100"
              />
            </label>
            <button
              type="button"
              onClick={() => onEventRemove(index)}
              disabled={events.length <= 2}
              title="Xóa sự kiện"
              className="mt-7 flex h-9 w-9 shrink-0 items-center justify-center rounded-md border border-gray-300 text-gray-500 hover:bg-gray-100 disabled:cursor-not-allowed disabled:opacity-30"
            >
              <Trash2 className="h-4 w-4" />
            </button>
          </div>
        ))}
      </div>

      <button
        type="button"
        onClick={onEventAdd}
        disabled={events.length >= 8}
        className="mt-3 flex h-9 w-full items-center justify-center gap-2 rounded-md border border-dashed border-gray-300 text-sm font-medium text-gray-600 hover:border-gray-500 hover:bg-gray-50 disabled:cursor-not-allowed disabled:opacity-40"
      >
        <Plus className="h-4 w-4" />
        Thêm sự kiện
      </button>

      <details className="mt-5 border-t border-gray-200 pt-4">
        <summary className="flex cursor-pointer list-none items-center justify-between text-sm font-semibold text-gray-800">
          Tùy chỉnh
          <ChevronDown className="h-4 w-4" />
        </summary>
        <div className={`mt-4 grid gap-3 ${compact ? 'grid-cols-2' : 'sm:grid-cols-2 lg:grid-cols-5'}`}>
          <NumberField label="Frame / sự kiện" value={config.initial_frames_per_event} min={20} max={1000} onChange={(value) => onConfigChange('initial_frames_per_event', value)} />
          <NumberField label="Video ứng viên" value={config.candidate_videos} min={1} max={100} onChange={(value) => onConfigChange('candidate_videos', value)} />
          <NumberField label="Video xếp hạng" value={config.top_videos} min={1} max={12} onChange={(value) => onConfigChange('top_videos', value)} />
          <NumberField label="Lambda / giây" value={config.lambda_per_second} min={0} max={1} step={0.0001} onChange={(value) => onConfigChange('lambda_per_second', value)} />
          <NumberField label="Cửa sổ (giây)" value={config.refine_window_seconds} min={0.5} max={20} step={0.5} onChange={(value) => onConfigChange('refine_window_seconds', value)} />
          <NumberField label="Bước frame thô" value={config.coarse_stride} min={1} max={30} onChange={(value) => onConfigChange('coarse_stride', value)} />
          <NumberField label="Bán kính tinh chỉnh" value={config.refine_radius_frames} min={1} max={100} onChange={(value) => onConfigChange('refine_radius_frames', value)} />
          <NumberField label="Ứng viên / sự kiện" value={config.candidates_per_event} min={1} max={20} onChange={(value) => onConfigChange('candidates_per_event', value)} />
          <NumberField label="Khoảng cách tối thiểu" value={config.min_candidate_gap} min={1} max={100} onChange={(value) => onConfigChange('min_candidate_gap', value)} />
          <NumberField label="Số đáp án" value={config.max_answers} min={1} max={100} onChange={(value) => onConfigChange('max_answers', value)} />
        </div>
        <div className="mt-4 flex items-center justify-between">
          <span className="text-sm font-medium text-gray-700">Tinh chỉnh frame</span>
          <button
            type="button"
            role="switch"
            aria-checked={config.refine}
            onClick={() => onConfigChange('refine', !config.refine)}
            className={`relative h-6 w-11 rounded-full transition-colors ${
              config.refine ? 'bg-blue-600' : 'bg-gray-300'
            }`}
          >
            <span
              className={`absolute top-1 h-4 w-4 rounded-full bg-white transition-transform ${
                config.refine ? 'translate-x-5' : 'translate-x-1'
              }`}
            />
          </button>
        </div>
      </details>

      <button
        type="button"
        onClick={onSearch}
        disabled={isLoading || !canSearch}
        className="mt-5 flex h-11 w-full items-center justify-center gap-2 rounded-lg bg-gradient-to-r from-blue-600 to-purple-600 px-4 text-sm font-semibold text-white shadow-md transition hover:from-blue-700 hover:to-purple-700 disabled:cursor-not-allowed disabled:from-gray-300 disabled:to-gray-300"
      >
        <Search className="h-4 w-4" />
        Tìm kiếm TRAKE
      </button>
    </div>
  );
}


export default function TrakePage() {
  const [events, setEvents] = useState(['', '']);
  const [config, setConfig] = useState<TrakeConfig>(DEFAULT_REQUEST);
  const [response, setResponse] = useState<TrakeSearchResponse | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [hasSearched, setHasSearched] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [visibleAnswers, setVisibleAnswers] = useState(20);

  const cleanEvents = useMemo(
    () => events.map((event) => event.trim()).filter(Boolean),
    [events],
  );

  const updateEvent = (index: number, value: string) => {
    setEvents((current) => current.map((event, i) => (i === index ? value : event)));
  };

  const addEvent = () => {
    setEvents((current) => (current.length < 8 ? [...current, ''] : current));
  };

  const removeEvent = (index: number) => {
    setEvents((current) => (
      current.length > 2 ? current.filter((_event, i) => i !== index) : current
    ));
  };

  const updateConfig: UpdateConfig = (key, value) => {
    setConfig((current) => ({ ...current, [key]: value }));
  };

  const runSearch = async () => {
    if (cleanEvents.length < 2) {
      setError('Vui lòng nhập ít nhất hai sự kiện.');
      return;
    }

    setHasSearched(true);
    setIsLoading(true);
    setError(null);
    setVisibleAnswers(20);
    try {
      const result = await searchTrake({ events: cleanEvents, ...config });
      setResponse(result);
    } catch (searchError) {
      setResponse(null);
      setError(searchError instanceof Error ? searchError.message : 'Không thể tìm kiếm TRAKE.');
    } finally {
      setIsLoading(false);
    }
  };

  const downloadCsv = () => {
    if (!response?.answers.length) return;
    const contents = response.answers.map((answer) => answer.csv_line).join('\n');
    const blob = new Blob([contents], { type: 'text/csv;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = 'trake_answers.csv';
    anchor.click();
    URL.revokeObjectURL(url);
  };

  const formProps = {
    events,
    config,
    isLoading,
    canSearch: cleanEvents.length >= 2,
    onEventChange: updateEvent,
    onEventAdd: addEvent,
    onEventRemove: removeEvent,
    onConfigChange: updateConfig,
    onSearch: runSearch,
  };

  if (!hasSearched) {
    return (
      <main className="h-full overflow-y-auto bg-gray-50 text-gray-950">
        <div className="flex min-h-full items-start justify-center bg-gradient-to-br from-blue-50 via-white to-purple-50 px-4 py-8 xl:items-center">
          <div className="w-full max-w-4xl">
            <div className="mb-8 text-center">
              <div className="mb-4 inline-flex h-20 w-20 items-center justify-center rounded-full bg-gradient-to-r from-blue-500 to-purple-600 shadow-lg">
                <ListOrdered className="h-10 w-10 text-white" />
              </div>
              <h1 className="mb-2 flex items-center justify-center gap-2 text-4xl font-bold text-gray-900">
                Tìm kiếm TRAKE
                <Sparkles className="h-8 w-8 text-yellow-500" />
              </h1>
              <p className="text-lg text-gray-600">
                Xếp hạng video và frame theo đúng thứ tự thời gian
              </p>
            </div>

            <div className="overflow-hidden rounded-2xl border border-gray-200 bg-white shadow-xl">
              <div className="p-6 sm:p-8">
                {error && (
                  <div className="mb-5 flex items-start gap-3 rounded-md border border-red-200 bg-red-50 p-4 text-sm text-red-800">
                    <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
                    <span>{error}</span>
                  </div>
                )}
                <TrakeForm {...formProps} />
              </div>
            </div>
          </div>
        </div>
      </main>
    );
  }

  return (
    <main className="h-full overflow-y-auto bg-gray-50 text-gray-950 lg:overflow-hidden">
      <div className="h-full px-4 py-4 sm:px-6 lg:px-8">
        <div className="grid min-h-full grid-cols-1 gap-4 lg:h-full lg:grid-cols-5">
          <aside className="lg:col-span-1 lg:h-full lg:overflow-y-auto">
            <Card className="flex h-full flex-col p-4">
              <div className="mb-4 flex items-center gap-2">
                <ListOrdered className="h-5 w-5 text-blue-600" />
                <h1 className="text-lg font-bold text-gray-900">TRAKE</h1>
              </div>
              <div className="min-h-0 flex-1 lg:overflow-y-auto lg:pr-1">
                <TrakeForm {...formProps} compact />
              </div>
            </Card>
          </aside>

          <section className="min-h-[360px] min-w-0 lg:col-span-4 lg:h-full lg:overflow-y-auto">
            {isLoading && (
              <div className="flex min-h-[360px] flex-col items-center justify-center gap-4 text-gray-600">
                <LoadingSpinner />
                <p className="text-sm">Đang tìm và tinh chỉnh chuỗi sự kiện...</p>
              </div>
            )}

            {!isLoading && error && (
              <div className="flex items-start gap-3 rounded-md border border-red-200 bg-red-50 p-4 text-sm text-red-800">
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
                <span>{error}</span>
              </div>
            )}

            {!isLoading && response && (
              <div>
                <div className="mb-5 flex flex-wrap items-center gap-3 border-b border-gray-200 pb-4">
                  <div>
                    <h2 className="text-lg font-semibold">Kết quả xếp hạng</h2>
                    <p className="mt-1 text-xs text-gray-500">
                      {response.answers.length} đáp án từ {response.ranked_videos.length} video
                      {response.timings.total_seconds !== undefined && (
                        <> trong {response.timings.total_seconds.toFixed(1)} giây</>
                      )}
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={downloadCsv}
                    disabled={!response.answers.length}
                    className="ml-auto flex h-9 items-center gap-2 rounded-md border border-gray-300 bg-white px-3 text-sm font-medium text-gray-700 hover:bg-gray-100 disabled:opacity-40"
                  >
                    <Download className="h-4 w-4" />
                    Tải CSV
                  </button>
                </div>

                {response.warnings.map((warning) => (
                  <div key={warning} className="mb-3 flex items-start gap-2 rounded-md border border-amber-200 bg-amber-50 p-3 text-xs text-amber-900">
                    <AlertTriangle className="h-4 w-4 shrink-0" />
                    {warning}
                  </div>
                ))}

                <div className="mb-5 overflow-x-auto border-b border-gray-200 pb-5">
                  <div className="flex min-w-max gap-2">
                    {response.ranked_videos.map((video) => (
                      <div key={video.video_id} className="w-44 rounded-md border border-gray-200 bg-white p-3">
                        <div className="flex items-center justify-between gap-2">
                          <span className="text-xs font-semibold text-gray-950">#{video.rank} {video.video_id}</span>
                          <span className="text-[11px] tabular-nums text-gray-500">{video.score.toFixed(3)}</span>
                        </div>
                        <p className="mt-2 truncate font-mono text-[11px] text-gray-600">
                          {video.coarse_frames.map((frame) => frame.frame_idx).join(' < ')}
                        </p>
                      </div>
                    ))}
                  </div>
                </div>

                {response.answers.slice(0, visibleAnswers).map((answer) => (
                  <TrakeAnswerRow key={`${answer.rank}-${answer.csv_line}`} answer={answer} />
                ))}

                {visibleAnswers < response.answers.length && (
                  <button
                    type="button"
                    onClick={() => setVisibleAnswers((current) => current + 20)}
                    className="mt-4 h-10 w-full rounded-md border border-gray-300 bg-white text-sm font-medium text-gray-700 hover:bg-gray-100"
                  >
                    Xem thêm
                  </button>
                )}
              </div>
            )}
          </section>
        </div>
      </div>
    </main>
  );
}
