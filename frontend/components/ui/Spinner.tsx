import { Loader2 } from "lucide-react";

export default function Spinner({ label = "Đang tải..." }: { label?: string }) {
  return (
    <div role="status" className="flex flex-col items-center justify-center gap-3 py-12 text-sm text-fg-muted">
      <Loader2 className="size-7 animate-spin text-primary" aria-hidden="true" />
      {label}
    </div>
  );
}
