"use client";

import { useState } from "react";
import { Download, ListOrdered } from "lucide-react";
import Hero from "@/components/layout/Hero";
import PageHeader from "@/components/layout/PageHeader";
import Workspace from "@/components/layout/Workspace";
import TrakeAnswerRow from "@/components/trake/TrakeAnswerRow";
import TrakeForm from "@/components/trake/TrakeForm";
import Alert from "@/components/ui/Alert";
import Button from "@/components/ui/Button";
import Card from "@/components/ui/Card";
import Spinner from "@/components/ui/Spinner";
import { searchTrake, toErrorMessage } from "@/lib/api";
import { downloadTextFile } from "@/lib/utils";
import { TrakeConfig, TrakeSearchResponse } from "@/types/trake";

const PAGE_SIZE = 20;

const DEFAULT_CONFIG: TrakeConfig = {
  initial_frames_per_event: 300,
  candidate_videos: 24,
  top_videos: 6,
  lambda_per_second: 0.01,
  refine: false,
  refine_window_seconds: 5,
  coarse_stride: 3,
  refine_radius_frames: 12,
  peaks_per_event: 3,
  candidates_per_event: 8,
  min_candidate_gap: 8,
  max_answers: 100,
};

export default function TrakePage() {
  const [events, setEvents] = useState(["", ""]);
  const [config, setConfig] = useState(DEFAULT_CONFIG);
  const [response, setResponse] = useState<TrakeSearchResponse | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [visible, setVisible] = useState(PAGE_SIZE);

  const runSearch = async () => {
    setIsLoading(true);
    setError(null);
    setVisible(PAGE_SIZE);
    try {
      setResponse(await searchTrake({ events: events.map((e) => e.trim()).filter(Boolean), ...config }));
    } catch (searchError) {
      setResponse(null);
      setError(toErrorMessage(searchError));
    } finally {
      setIsLoading(false);
    }
  };

  const form = (
    <TrakeForm
      events={events}
      config={config}
      isLoading={isLoading}
      onEventsChange={setEvents}
      onConfigChange={(patch) => setConfig((current) => ({ ...current, ...patch }))}
      onSubmit={runSearch}
    />
  );

  if (!response && !isLoading && !error) {
    return (
      <Hero icon={ListOrdered} title="Tìm chuỗi sự kiện (TRAKE)" subtitle="Mô tả các sự kiện theo đúng thứ tự thời gian, hệ thống xếp hạng video và frame tương ứng.">
        {form}
      </Hero>
    );
  }

  return (
    <Workspace sidebar={form}>
      {isLoading && <Spinner label="Đang tìm và tinh chỉnh chuỗi sự kiện..." />}
      {!isLoading && error && <Alert>{error}</Alert>}

      {!isLoading && response && (
        <div className="space-y-4">
          <PageHeader
            title="Kết quả xếp hạng"
            description={
              `${response.answers.length} đáp án từ ${response.ranked_videos.length} video` +
              (response.timings.total_seconds !== undefined ? ` · ${response.timings.total_seconds.toFixed(1)} giây` : "")
            }
            actions={
              <Button
                variant="secondary"
                disabled={!response.answers.length}
                onClick={() => downloadTextFile("trake_answers.csv", response.answers.map((a) => a.csv_line).join("\n"))}
              >
                <Download className="size-4" aria-hidden="true" />
                Tải CSV
              </Button>
            }
          />

          {response.warnings.map((warning) => (
            <Alert key={warning} tone="warning">
              {warning}
            </Alert>
          ))}

          <ul className="flex gap-2 overflow-x-auto pb-1" aria-label="Video được xếp hạng">
            {response.ranked_videos.map((video) => (
              <li key={video.video_id}>
                <Card className="w-48 p-3">
                  <div className="flex justify-between gap-2 font-mono text-xs">
                    <span className="font-semibold">
                      #{video.rank} {video.video_id}
                    </span>
                    <span className="text-fg-muted">{video.score.toFixed(3)}</span>
                  </div>
                  <p className="mt-2 truncate font-mono text-xs text-fg-muted">
                    {video.coarse_frames.map((frame) => frame.frame_idx).join(" → ")}
                  </p>
                </Card>
              </li>
            ))}
          </ul>

          {response.answers.slice(0, visible).map((answer) => (
            <TrakeAnswerRow key={`${answer.rank}-${answer.video_id}`} answer={answer} />
          ))}

          {visible < response.answers.length && (
            <Button variant="secondary" className="w-full" onClick={() => setVisible((v) => v + PAGE_SIZE)}>
              Xem thêm ({response.answers.length - visible})
            </Button>
          )}
        </div>
      )}
    </Workspace>
  );
}
