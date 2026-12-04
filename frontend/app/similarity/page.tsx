/* eslint-disable @next/next/no-img-element -- query frame served by the retrieval backend */
"use client";

import { Suspense } from "react";
import { useSearchParams } from "next/navigation";
import { ImageOff, SearchX } from "lucide-react";
import FrameGridSkeleton from "@/components/frames/FrameGridSkeleton";
import FrameResults from "@/components/frames/FrameResults";
import PageHeader from "@/components/layout/PageHeader";
import Alert from "@/components/ui/Alert";
import Card from "@/components/ui/Card";
import EmptyState from "@/components/ui/EmptyState";
import Spinner from "@/components/ui/Spinner";
import { useAsync } from "@/hooks/useAsync";
import { keyframeUrl, searchSimilar } from "@/lib/api";

function SimilarityContent() {
  const params = useSearchParams();
  const frameId = params.get("frame_id");
  const { data, error, isLoading } = useAsync(frameId, searchSimilar);

  return (
    <div className="p-4 sm:p-6">
      <PageHeader back title="Frame tương tự" description={frameId && <span className="font-mono">{frameId}</span>} />

      {!frameId ? (
        <EmptyState icon={ImageOff} title="Chưa chọn ảnh truy vấn" description="Mở trang này từ một frame trong kết quả tìm kiếm." />
      ) : (
        <>
          <Card className="mb-5 w-72 max-w-full overflow-hidden">
            <img src={keyframeUrl(frameId)} alt="Ảnh truy vấn" className="aspect-video w-full object-cover" />
          </Card>
          {error && <Alert className="mb-4">{error}</Alert>}
          {isLoading && <FrameGridSkeleton />}
          {data && data.length > 0 && <FrameResults frames={data} />}
          {data?.length === 0 && <EmptyState icon={SearchX} title="Không tìm thấy frame tương tự" />}
        </>
      )}
    </div>
  );
}

export default function SimilarityPage() {
  return (
    <Suspense fallback={<Spinner />}>
      <SimilarityContent />
    </Suspense>
  );
}
