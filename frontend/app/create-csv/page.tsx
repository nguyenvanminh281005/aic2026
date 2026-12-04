"use client";

import { Suspense, useMemo, useRef } from "react";
import { Upload } from "lucide-react";
import CsvConfigForm from "@/components/csv/CsvConfigForm";
import CsvPreview from "@/components/csv/CsvPreview";
import QueryFileTabs from "@/components/csv/QueryFileTabs";
import PageHeader from "@/components/layout/PageHeader";
import Button from "@/components/ui/Button";
import Spinner from "@/components/ui/Spinner";
import VideoInspector from "@/components/video/VideoInspector";
import { useCsvWorkspace } from "@/hooks/useCsvWorkspace";
import { useFrameCursor } from "@/hooks/useFrameCursor";
import { useUrlPosition } from "@/hooks/useUrlPosition";
import { isCompleteVideoId, useVideoMetadata } from "@/hooks/useVideoMetadata";
import { buildPreview, csvFilename } from "@/lib/csv";

function CreateCsvContent() {
  const inputRef = useRef<HTMLInputElement>(null);
  const workspace = useCsvWorkspace();
  const { config, update, activeFile } = workspace;
  const video = useVideoMetadata(config.videoName);
  const position = { frameIdx: config.frameIdx, timestamp: config.timestamp };
  const cursor = useFrameCursor({
    cursorKey: `${activeFile?.name ?? ""}:${config.videoName}`,
    position,
    fps: video.metadata?.fps,
    onChange: update,
  });
  useUrlPosition(update);

  const preview = useMemo(() => buildPreview(config), [config]);

  return (
    <div className="p-4 sm:p-6">
      <PageHeader
        back
        title="Tạo file CSV"
        description="Chọn frame trên video rồi xuất file CSV."
        actions={
          <Button variant="secondary" onClick={() => inputRef.current?.click()}>
            <Upload className="size-4" aria-hidden="true" />
            Tải lên query (.txt)
          </Button>
        }
      />
      <input
        ref={inputRef}
        type="file"
        accept=".txt"
        multiple
        hidden
        onChange={(event) => {
          void workspace.addFiles([...(event.target.files ?? [])]);
          event.target.value = "";
        }}
      />

      {workspace.files.length > 0 && (
        <QueryFileTabs
          files={workspace.files}
          activeIndex={workspace.activeIndex}
          onSelect={workspace.select}
          onRemove={workspace.removeFile}
        />
      )}

      <div className="grid items-start gap-4 lg:grid-cols-12">
        <div className="space-y-4 lg:col-span-5">
          <CsvConfigForm config={config} fps={video.metadata?.fps} videoError={video.error} cursor={cursor} onChange={update} />
          <CsvPreview
            queryType={config.queryType}
            preview={preview}
            filename={csvFilename(config, activeFile?.name)}
            canExport={isCompleteVideoId(config.videoName)}
          />
        </div>
        <div className="lg:sticky lg:top-4 lg:col-span-7">
          <VideoInspector
            videoId={config.videoName}
            position={position}
            video={video}
            cursor={cursor}
            onPickSample={(videoName) => update({ videoName })}
          />
        </div>
      </div>
    </div>
  );
}

export default function CreateCsvPage() {
  return (
    <Suspense fallback={<Spinner />}>
      <CreateCsvContent />
    </Suspense>
  );
}
