"use client";

import { useState } from "react";
import { Search, SearchX } from "lucide-react";
import FrameGridSkeleton from "@/components/frames/FrameGridSkeleton";
import FrameResults from "@/components/frames/FrameResults";
import Hero from "@/components/layout/Hero";
import Workspace from "@/components/layout/Workspace";
import PromptReadingNote from "@/components/search/PromptReadingNote";
import SearchForm from "@/components/search/SearchForm";
import Alert from "@/components/ui/Alert";
import EmptyState from "@/components/ui/EmptyState";
import { useStoredState } from "@/hooks/useStoredState";
import { searchByImage, searchByText, TextQuery, toErrorMessage } from "@/lib/api";
import { FrameResult, PromptReading } from "@/types/search";

/** Merges several result lists, keeping the best score for repeated frames. */
function mergeResults(lists: FrameResult[][]) {
  const best = new Map<string, FrameResult>();
  for (const frame of lists.flat()) {
    const existing = best.get(frame.frame_id);
    if (!existing || (frame.score ?? 0) > (existing.score ?? 0)) best.set(frame.frame_id, frame);
  }
  return [...best.values()];
}

const EMPTY_QUERY: TextQuery = { query: "", ocr: "", asr: "" };

export default function SearchPage() {
  const [values, setValues] = useStoredState("goldenball_search", EMPTY_QUERY);
  const [image, setImage] = useState<File | null>(null);
  const [results, setResults] = useState<FrameResult[] | null>(null);
  const [reading, setReading] = useState<{ typed: string; reading: PromptReading } | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const runSearch = async (query = values.query, asTyped = false) => {
    setIsLoading(true);
    setError(null);
    setReading(null);
    try {
      const requests: Promise<FrameResult[]>[] = [];
      if (query.trim() || values.ocr.trim() || values.asr.trim()) {
        requests.push(
          searchByText({ ...values, query }, asTyped).then((result) => {
            setReading({ typed: query, reading: result.reading });
            return result.frames;
          }),
        );
      }
      if (image) requests.push(searchByImage(image));
      setResults(mergeResults(await Promise.all(requests)));
    } catch (searchError) {
      setError(toErrorMessage(searchError));
      setResults([]);
    } finally {
      setIsLoading(false);
    }
  };

  const searchAgain = (query: string, asTyped = false) => {
    setValues((current) => ({ ...current, query }));
    runSearch(query, asTyped);
  };

  const form = (
    <SearchForm
      values={values}
      image={image}
      isLoading={isLoading}
      onChange={(patch) => setValues((current) => ({ ...current, ...patch }))}
      onImageChange={setImage}
      onSubmit={() => runSearch()}
    />
  );

  if (results === null && !isLoading) {
    return (
      <Hero icon={Search} title="Tìm khoảnh khắc trong video" subtitle="Mô tả bằng lời hoặc đưa một bức ảnh, hệ thống trả về những khung hình khớp nhất.">
        {form}
      </Hero>
    );
  }

  return (
    <Workspace sidebar={form}>
      <h1 className="sr-only">Kết quả tìm kiếm</h1>
      {error && <Alert className="mb-4">{error}</Alert>}
      {reading && !isLoading && <PromptReadingNote {...reading} onSearch={searchAgain} />}
      {isLoading ? (
        <FrameGridSkeleton />
      ) : results && results.length > 0 ? (
        <FrameResults frames={results} />
      ) : (
        !error && <EmptyState icon={SearchX} title="Không có kết quả" description="Thử mô tả khác, ngắn gọn hơn." />
      )}
    </Workspace>
  );
}
