"use client";

import Alert from "@/components/ui/Alert";
import { useAsync } from "@/hooks/useAsync";
import { getModelsAwake } from "@/lib/api";

/** Most searches are over by then, and need no explanation. */
const PATIENCE_MS = 600;

const checkModels = async () => {
  await new Promise((resolve) => setTimeout(resolve, PATIENCE_MS));
  return getModelsAwake();
};

/** Shown while a search runs: explains the wait when the models have to be loaded first. */
export default function WakingNote() {
  const { data: awake } = useAsync("models", checkModels);
  if (awake !== false) return null;
  return (
    <Alert tone="info" className="mb-4">
      Đang đánh thức model. Lâu không ai tìm nên hệ thống đã tạm nghỉ, lần tìm này sẽ mất thêm vài giây.
    </Alert>
  );
}
