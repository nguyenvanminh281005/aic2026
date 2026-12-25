"use client";

import { Suspense, useState } from "react";
import { Download, ListOrdered } from "lucide-react";
import Hero from "@/components/layout/Hero";
import PageHeader from "@/components/layout/PageHeader";
import Workspace from "@/components/layout/Workspace";
import TrakeAnswerRow from "@/components/trake/TrakeAnswerRow";
import TrakeForm, { MIN_EVENTS } from "@/components/trake/TrakeForm";
import Alert from "@/components/ui/Alert";
import Button from "@/components/ui/Button";
import Card from "@/components/ui/Card";
import Spinner from "@/components/ui/Spinner";
import { useScrollMemory } from "@/hooks/useScrollMemory";
import { useUrlSearch } from "@/hooks/useUrlSearch";
import { searchTrake } from "@/lib/api";
import { downloadTextFile } from "@/lib/utils";
import { TrakeConfig } from "@/types/trake";

const PAGE_SIZE = 20;

const DEFAULT_CONFIG: TrakeConfig = {
  initial_frames_per_event: 300,
  candidate_videos: 24,
  top_videos: 6,
  lambda_per_second: 0.01,
  refine_window_seconds: 5,
  candidates_per_event: 8,
  min_candidate_gap: 8,
  max_answers: 100,
};

const CONFIG_KEYS = Object.keys(DEFAULT_CONFIG) as (keyof TrakeConfig)[];

/** One `e` per event, plus the settings that differ from the defaults. */
function readParams(params: URLSearchParams) {
  const config = { ...DEFAULT_CONFIG };
  for (const key of CONFIG_KEYS) {
    const value = params.get(key);
    if (value && Number.isFinite(Number(value))) config[key] = Number(value);
  }
  return { events: params.getAll("e"), config };
}

function writeParams(events: string[], config: TrakeConfig) {
  const params = new URLSearchParams();
  for (const event of events) if (event.trim()) params.append("e", event.trim());
  for (const key of CONFIG_KEYS) if (config[key] !== DEFAULT_CONFIG[key]) params.set(key, String(config[key]));
  return params;
}

const runSearch = (params: URLSearchParams) => {
  const { events, config } = readParams(params);
  return searchTrake({ events, ...config });
};

const withBlanks = (events: string[]) => [...events, "", ""].slice(0, Math.max(MIN_EVENTS, events.length));

function TrakeView() {
  const { params, url, attempt, result: response, error, isLoading, submit } = useUrlSearch(runSearch);
  const searched = readParams(params);
  const [events, setEvents] = useState(() => withBlanks(searched.events));
  const [config, setConfig] = useState(searched.config);
  const [visible, setVisible] = useState(PAGE_SIZE);
  const [draftUrl, setDraftUrl] = useState(url);
  if (draftUrl !== url) {
    // Another search was opened, for example with the Back button.
    setDraftUrl(url);
    setEvents(withBlanks(searched.events));
    setConfig(searched.config);
    setVisible(PAGE_SIZE);
  }
  useScrollMemory(url, Boolean(response));

  const form = (
    <TrakeForm
      events={events}
      config={config}
      isLoading={isLoading}
      onEventsChange={setEvents}
      onConfigChange={(patch) => setConfig((current) => ({ ...current, ...patch }))}
      onSubmit={() => submit(writeParams(events, config))}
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
    <Workspace sidebar={form} summary={searched.events.join(" → ")} searchKey={`${attempt} ${url}`}>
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

export default function TrakePage() {
  return (
    <Suspense fallback={<Spinner />}>
      <TrakeView />
    </Suspense>
  );
}
