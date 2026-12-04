"use client";

import { useCallback, useState } from "react";
import { createQueryFile, DEFAULT_CSV_CONFIG } from "@/lib/csv";
import { CSVConfig, QueryFile } from "@/types/csv";
import { useStoredState } from "./useStoredState";

const NO_FILES: QueryFile[] = [];

/** Uploaded query files plus the configuration currently being edited, persisted locally. */
export function useCsvWorkspace() {
  const [files, setFiles] = useStoredState("csv-query-files", NO_FILES);
  const [draft, setDraft] = useStoredState("goldenball_csv_draft", DEFAULT_CSV_CONFIG);
  const [selected, setSelected] = useState(0);

  const activeIndex = Math.min(selected, Math.max(files.length - 1, 0));
  const activeFile = files[activeIndex] as QueryFile | undefined;
  const config: CSVConfig = { ...DEFAULT_CSV_CONFIG, ...(activeFile ?? draft) };

  const update = useCallback(
    (patch: Partial<CSVConfig>) => {
      setFiles((current) => current.map((file, i) => (i === activeIndex ? { ...file, ...patch } : file)));
      setDraft((current) => ({ ...current, ...patch }));
    },
    [activeIndex, setFiles, setDraft],
  );

  const addFiles = async (uploads: File[]) => {
    const parsed = await Promise.all(uploads.map(async (file) => createQueryFile(file.name, await file.text())));
    setFiles((current) => [...current, ...parsed.filter((file) => current.every((f) => f.name !== file.name))]);
  };

  const removeFile = (index: number) => {
    setFiles((current) => current.filter((_, i) => i !== index));
    if (index < activeIndex) setSelected(activeIndex - 1);
  };

  return { files, activeIndex, activeFile, config, update, select: setSelected, addFiles, removeFile };
}
