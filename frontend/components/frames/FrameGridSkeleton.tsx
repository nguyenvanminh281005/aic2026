export default function FrameGridSkeleton() {
  return (
    <div role="status" aria-label="Đang tìm kiếm" className="grid grid-cols-[repeat(auto-fill,minmax(13rem,1fr))] gap-3">
      {Array.from({ length: 12 }, (_, index) => (
        <div key={index} className="animate-pulse overflow-hidden rounded-xl border border-line bg-surface">
          <div className="aspect-video bg-surface-2" />
          <div className="m-2 h-12 rounded bg-surface-2" />
        </div>
      ))}
    </div>
  );
}
