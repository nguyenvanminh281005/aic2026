"use client";

import { Suspense, useCallback, useState } from "react";
import { Search, SearchX } from "lucide-react";
import FrameGridSkeleton from "@/components/frames/FrameGridSkeleton";
import FrameResults from "@/components/frames/FrameResults";
import Hero from "@/components/layout/Hero";
import Workspace from "@/components/layout/Workspace";
import ExamplePrompts from "@/components/search/ExamplePrompts";
import PromptReadingNote from "@/components/search/PromptReadingNote";
import SearchForm from "@/components/search/SearchForm";
import WakingNote from "@/components/search/WakingNote";
import Alert from "@/components/ui/Alert";
import EmptyState from "@/components/ui/EmptyState";
import Spinner from "@/components/ui/Spinner";
import { useAsync } from "@/hooks/useAsync";
import { useScrollMemory } from "@/hooks/useScrollMemory";
import { useUrlSearch } from "@/hooks/useUrlSearch";
import { getCollection, searchByImage, searchByText, TextQuery } from "@/lib/api";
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

/** Pictures cannot go in a URL, so it holds an id that only this tab can resolve. */
const pictures = new Map<string, File>();

function pictureId(file: File) {
  for (const [id, known] of pictures) if (known === file) return id;
  const id = Date.now().toString(36);
  pictures.set(id, file);
  return id;
}

interface Draft extends TextQuery {
  image: File | null;
}

const readDraft = (params: URLSearchParams): Draft => ({
  query: params.get("q") ?? "",
  ocr: params.get("ocr") ?? "",
  asr: params.get("asr") ?? "",
  image: pictures.get(params.get("image") ?? "") ?? null,
});

function writeDraft({ query, ocr, asr, image }: Draft, asTyped = false) {
  const params = new URLSearchParams();
  for (const [key, value] of [["q", query], ["ocr", ocr], ["asr", asr]]) if (value.trim()) params.set(key, value.trim());
  if (asTyped) params.set("as_typed", "1");
  if (image) params.set("image", pictureId(image));
  return params;
}

async function runSearch(params: URLSearchParams) {
  const { image, ...text } = readDraft(params);
  if (params.has("image") && !image) {
    throw new Error("Đường dẫn không lưu được ảnh. Hãy chọn lại ảnh rồi bấm Tìm kiếm.");
  }
  let reading: PromptReading | null = null;
  const requests: Promise<FrameResult[]>[] = [];
  if (text.query || text.ocr || text.asr) {
    requests.push(
      searchByText(text, params.has("as_typed")).then((result) => {
        reading = result.reading;
        return result.frames;
      }),
    );
  }
  if (image) requests.push(searchByImage(image));
  const frames = mergeResults(await Promise.all(requests));
  return { frames, reading: reading as PromptReading | null };
}

const loadCollection = () => getCollection();

function SearchView() {
  const { params, url, attempt, result, error, isLoading, submit } = useUrlSearch(runSearch);
  const [draft, setDraft] = useState(() => readDraft(params));
  const [draftUrl, setDraftUrl] = useState(url);
  if (draftUrl !== url) {
    // Another search was opened, for example with the Back button.
    setDraftUrl(url);
    setDraft(readDraft(params));
  }
  const setImage = useCallback((image: File | null) => setDraft((current) => ({ ...current, image })), []);
  const idle = !result && !isLoading && !error;
  const { data: collection } = useAsync(idle ? "collection" : null, loadCollection);
  useScrollMemory(url, Boolean(result));

  const searchAgain = (query: string, asTyped = false) => submit(writeDraft({ ...draft, query }, asTyped));

  const form = (
    <SearchForm
      values={draft}
      image={draft.image}
      isLoading={isLoading}
      onChange={(patch) => setDraft((current) => ({ ...current, ...patch }))}
      onImageChange={setImage}
      onSubmit={() => submit(writeDraft(draft))}
    />
  );

  if (idle) {
    const size = collection ? `${collection.videos} video, khoảng ${collection.hours} giờ` : "Kho video";
    return (
      <Hero
        icon={Search}
        title="Tìm khoảnh khắc trong video"
        subtitle={`${size}: bản tin 60 Giây, múa lân Cúp Chợ Lớn và bài giảng ôn thi THPT. Mô tả cảnh bạn cần, hệ thống mở đúng đoạn đó.`}
        footer={<ExamplePrompts examples={collection?.examples ?? []} onSearch={searchAgain} />}
      >
        {form}
      </Hero>
    );
  }

  const typed = params.get("q") ?? "";
  return (
    <Workspace sidebar={form} summary={typed || params.get("ocr") || params.get("asr") || "Tìm bằng ảnh"} searchKey={`${attempt} ${url}`}>
      <h1 className="sr-only">Kết quả tìm kiếm</h1>
      {error && <Alert className="mb-4">{error}</Alert>}
      {result?.reading && <PromptReadingNote reading={result.reading} typed={typed} onSearch={searchAgain} />}
      {isLoading && (
        <>
          <WakingNote />
          <FrameGridSkeleton />
        </>
      )}
      {result &&
        (result.frames.length > 0 ? (
          <FrameResults frames={result.frames} />
        ) : (
          <EmptyState icon={SearchX} title="Không có kết quả" description="Thử mô tả khác, ngắn gọn hơn." />
        ))}
    </Workspace>
  );
}

export default function SearchPage() {
  return (
    <Suspense fallback={<Spinner />}>
      <SearchView />
    </Suspense>
  );
}
