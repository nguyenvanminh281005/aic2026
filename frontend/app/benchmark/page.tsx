"use client";

import { Cpu, Gauge } from "lucide-react";
import ImprovementCard from "@/components/benchmark/ImprovementCard";
import MetricTable from "@/components/benchmark/MetricTable";
import PageHeader from "@/components/layout/PageHeader";
import Alert from "@/components/ui/Alert";
import Card from "@/components/ui/Card";
import EmptyState from "@/components/ui/EmptyState";
import Spinner from "@/components/ui/Spinner";
import { useAsync } from "@/hooks/useAsync";
import { getBenchmarkReport } from "@/lib/api";
import { Latency, RetrievalMetric, RetrievalScores, TrakeScores } from "@/types/benchmark";

const LANGUAGES: Record<string, string> = {
  en: "Tiếng Anh · chỉ SigLIP2",
  en_fused: "Tiếng Anh · SigLIP2 + PE-Core (mặc định)",
  vi: "Tiếng Việt · chỉ SigLIP2, không dịch",
  vi_translated: "Tiếng Việt · SigLIP2, có dịch",
  vi_fused: "Tiếng Việt · có dịch, SigLIP2 + PE-Core (mặc định)",
};
const DEFAULT_RETRIEVAL = new Set(["en_fused", "vi_fused"]);
const RETRIEVAL_COLUMNS: RetrievalMetric[] = ["recall@1", "recall@5", "recall@10", "recall@100", "ndcg@10", "mrr", "video_recall@10"];
const GROUPS: Record<string, string> = {
  L21: "L21 · 60 Giây Sáng",
  L22: "L22 · 60 Giây Chiều",
  L24: "L24 · Múa lân",
};
const LATENCY_LABELS: Record<string, string> = {
  text_encode_siglip: "Mã hóa câu truy vấn, chỉ SigLIP2 (GPU)",
  text_encode: "Mã hóa câu truy vấn, SigLIP2 + PE-Core (GPU)",
  vector_search_top100: "Tìm top-100 trong Milvus",
  text_search_end_to_end: "Tìm bằng văn bản (tổng)",
  image_encode: "Mã hóa một ảnh, hai model (GPU)",
  trake_search: "TRAKE (không refine)",
  translate_vi: "Dịch một câu tiếng Việt (GPU)",
  text_search_vi_end_to_end: "Tìm bằng câu tiếng Việt (tổng, có dịch)",
};
const MEMORY_LABELS: Record<string, string> = {
  model_weights_gb: "VRAM: SigLIP2",
  pe_weights_gb: "VRAM: PE-Core",
  peak_text_query_gb: "VRAM đỉnh: một truy vấn văn bản",
  peak_image_batch32_gb: "VRAM đỉnh: batch 32 ảnh",
  translator_weights_gb: "VRAM: model dịch",
};

const GROUP_COLUMNS: { header: string; lang: string; metric: RetrievalMetric }[] = [
  { header: "Recall@1 (EN)", lang: "en_fused", metric: "recall@1" },
  { header: "Recall@10 (EN)", lang: "en_fused", metric: "recall@10" },
  { header: "Recall@1 (VI)", lang: "vi_fused", metric: "recall@1" },
  { header: "Recall@10 (VI)", lang: "vi_fused", metric: "recall@10" },
];

const loadReport = () => getBenchmarkReport();
/** Fixed decimals keep table columns aligned. */
const fixed = (value: number, digits = 3) => value.toFixed(digits);

/** A score with its 95% interval underneath, when the report has one. */
function Score({ scores, metric }: { scores?: RetrievalScores; metric: RetrievalMetric }) {
  const interval = scores?.ci95?.[metric];
  return (
    <>
      {fixed(scores?.[metric] ?? 0)}
      {interval && (
        <span className="block whitespace-nowrap text-xs font-normal text-fg-muted">
          {fixed(interval[0], 2)}–{fixed(interval[1], 2)}
        </span>
      )}
    </>
  );
}

function Section({ title, description, children }: { title: string; description?: string; children: React.ReactNode }) {
  return (
    <section className="space-y-3">
      <div>
        <h2 className="text-base font-semibold">{title}</h2>
        {description && <p className="text-sm text-fg-muted">{description}</p>}
      </div>
      {children}
    </section>
  );
}

export default function BenchmarkPage() {
  const { data: report, error, isLoading } = useAsync("report", loadReport);

  if (isLoading) return <Spinner label="Đang tải kết quả benchmark..." />;
  if (error || !report) {
    return (
      <div className="p-4 sm:p-6">
        <PageHeader title="Benchmark" />
        {error?.includes("404") ? (
          <EmptyState icon={Gauge} title="Chưa có kết quả" description="Chạy backend/scripts/run_benchmark.py để tạo báo cáo." />
        ) : (
          <Alert>{error}</Alert>
        )}
      </div>
    );
  }

  const trakeRows = report.trake.map((row) => ({
    variant: row.variant,
    en: row.en as TrakeScores,
    vi: row.vi as TrakeScores,
    isDefault: row.variant.includes("(mặc định)"),
  }));
  const retrievalRows = Object.entries(report.retrieval).map(([lang, metrics]) => ({ lang, metrics }));
  const byGroup = report.retrieval.en_fused?.groups;
  const groupRows = Object.keys(byGroup ?? {});
  const measured = report.retrieval_measured;
  const latencyRows = Object.entries(report.latency).map(([name, value]) => ({ name, value }));
  const generated = new Date(report.generated_at).toLocaleString("vi-VN");

  return (
    <div className="mx-auto max-w-6xl space-y-8 p-4 sm:p-6">
      <PageHeader
        title="Benchmark"
        description={`Đo trên ${report.index.keyframes.toLocaleString("vi-VN")} keyframe của ${report.index.videos} video · cập nhật ${generated}`}
      />

      <Section title="Đã cải tiến được gì" description="So sánh trước và sau khi tái cấu trúc, cùng một máy và cùng bộ dữ liệu.">
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
          {report.improvements.map((item) => (
            <ImprovementCard key={item.title} item={item} />
          ))}
        </div>
      </Section>

      <Section title="Chất lượng tìm kiếm" description={`Mỗi mô tả sự kiện là một truy vấn; đúng khi keyframe nằm trong ±${report.dataset.window_seconds} giây quanh khoảnh khắc được mô tả.`}>
        <MetricTable
          caption={`Tìm frame bằng văn bản · ${report.retrieval.en?.queries ?? 0} truy vấn`}
          rows={retrievalRows}
          rowKey={(row) => row.lang}
          highlight={(row) => DEFAULT_RETRIEVAL.has(row.lang)}
          columns={[
            { header: "Ngôn ngữ", cell: (row) => LANGUAGES[row.lang] ?? row.lang },
            ...RETRIEVAL_COLUMNS.map((key) => ({
              header: key === "video_recall@10" ? "Đúng video @10" : key.replace("recall", "Recall").replace("ndcg", "nDCG").replace("mrr", "MRR"),
              numeric: true,
              cell: (row: { metrics: RetrievalScores }) => <Score scores={row.metrics} metric={key} />,
            })),
          ]}
          note="Recall@K: tỉ lệ truy vấn có frame đúng trong K kết quả đầu. nDCG@10 thưởng cho việc xếp frame đúng lên cao. MRR: trung bình nghịch đảo thứ hạng của frame đúng đầu tiên. Số nhỏ là khoảng tin cậy 95%, tính bằng cách lấy mẫu lại theo từng video 10.000 lần: nếu bộ câu hỏi lấy từ những video khác cùng loại thì điểm thường rơi vào khoảng đó."
        />
        {groupRows.length > 0 && (
          <MetricTable
            caption="Theo nhóm video, cấu hình mặc định"
            rows={groupRows}
            rowKey={(group) => group}
            columns={[
              { header: "Nhóm", cell: (group) => GROUPS[group] ?? group },
              { header: "Truy vấn", numeric: true, cell: (group) => String(byGroup?.[group].queries) },
              { header: "Video", numeric: true, cell: (group) => String(byGroup?.[group].videos) },
              ...GROUP_COLUMNS.map(({ header, lang, metric }) => ({
                header,
                numeric: true,
                cell: (group: string) => <Score scores={report.retrieval[lang].groups?.[group]} metric={metric} />,
              })),
            ]}
            note={
              "Múa lân khó hơn hẳn bản tin. Nhóm này có ít video trong bộ câu hỏi nên khoảng tin cậy rất rộng." +
              (measured ? ` Hai bảng này tính lại ngày ${new Date(measured.at).toLocaleDateString("vi-VN")}. Bài giảng (L25) thêm vào sau nên chưa có trong bộ câu hỏi.` : "")
            }
          />
        )}
      </Section>

      {report.second_model && (
        <Section
          title="Chọn model thứ hai"
          description="Model thứ hai mã hóa cùng các keyframe; điểm hai model được chuẩn hóa z-score rồi cộng có trọng số, nên Milvus vẫn chỉ tìm một lần."
        >
          <MetricTable
            caption="nDCG@10 khi tìm chính xác trên toàn bộ keyframe"
            rows={report.second_model.choice}
            rowKey={(row) => row.setup}
            highlight={(row) => row.setup.includes("(đang dùng)")}
            columns={[
              { header: "Cấu hình", cell: (row) => row.setup },
              { header: "Tiếng Anh", numeric: true, cell: (row) => fixed(row.ndcg_en) },
              { header: "Tiếng Việt", numeric: true, cell: (row) => fixed(row.ndcg_vi) },
              { header: "Nửa không dùng để chọn trọng số (EN)", numeric: true, cell: (row) => fixed(row.held_out_en) },
              { header: "Ảnh/giây", numeric: true, cell: (row) => (row.images_per_s === null ? "–" : String(row.images_per_s)) },
              { header: "VRAM (GB)", numeric: true, cell: (row) => fixed(row.vram_gb, 1) },
            ]}
            note="Trọng số được chọn trên một nửa số truy vấn; cột thứ tư là điểm trên nửa còn lại, nên không bị chọn quá khớp. Trộn z-score tốt hơn RRF vì RRF bỏ mất khoảng cách giữa các điểm. Thêm MetaCLIP 2 làm model thứ ba không cải thiện thêm. jina-clip-v2 bị loại vì không chạy được với transformers 5."
          />
        </Section>
      )}

      {report.translation && (
        <Section
          title="Chọn model dịch tiếng Việt"
          description="SigLIP2 hiểu tiếng Anh tốt hơn nhiều, nên câu có dấu tiếng Việt được dịch sang tiếng Anh trước khi mã hóa. Câu tiếng Anh không bị ảnh hưởng."
        >
          <MetricTable
            caption={`Cùng ${report.retrieval.vi?.queries ?? 0} mô tả tiếng Việt`}
            rows={report.translation.choice}
            rowKey={(row) => row.translator}
            highlight={(row) => row.translator.includes("(đang dùng)")}
            columns={[
              { header: "Cách dịch", cell: (row) => row.translator },
              { header: "Recall@1", numeric: true, cell: (row) => fixed(row["recall@1"]) },
              { header: "nDCG@10", numeric: true, cell: (row) => fixed(row["ndcg@10"]) },
              { header: "Thêm (ms)", numeric: true, cell: (row) => String(row.latency_ms) },
              { header: "VRAM (GB)", numeric: true, cell: (row) => fixed(row.vram_gb, 2) },
            ]}
            note={`Đo khi chọn model. Qwen3.5-9B chỉ hơn một chút nhưng cần 6.6 GB VRAM và chậm hơn 3 lần, nên dùng envit5. Trộn ${report.translation.weight} vector bản dịch với ${(1 - report.translation.weight).toFixed(1)} vector câu gốc giữ lại những từ dịch sai hoặc tên riêng.`}
          />
        </Section>
      )}

      <Section title="TRAKE: tìm chuỗi sự kiện theo thứ tự" description="Điểm chính thức của cuộc thi: trung bình R@1, 5, 20, 50, 100 trên các đáp án.">
        <MetricTable
          caption={`${report.dataset.queries} truy vấn, mỗi truy vấn 3–4 sự kiện`}
          rows={trakeRows}
          rowKey={(row) => row.variant}
          highlight={(row) => row.isDefault}
          columns={[
            { header: "Biến thể", cell: (row) => <span className={row.isDefault ? "font-semibold" : undefined}>{row.variant}</span> },
            { header: "Điểm (EN)", numeric: true, cell: (row) => fixed(row.en.score) },
            { header: "Điểm (VI)", numeric: true, cell: (row) => fixed(row.vi.score) },
            { header: "Đúng video #1 (EN)", numeric: true, cell: (row) => fixed(row.en["video@1"]) },
            { header: "Đúng frame #1 (EN)", numeric: true, cell: (row) => fixed(row.en["events@1"]) },
            { header: "Giây/truy vấn", numeric: true, cell: (row) => fixed(row.en.seconds_per_query) },
          ]}
          note="Dòng tô màu là cấu hình mặc định. Giới hạn khoảng cách 60 giây cho điểm cao hơn một chút nhưng không được bật, vì bộ dữ liệu sinh các sự kiện cách nhau tối đa 40 giây nên kết quả đó dễ bị thiên lệch."
        />
      </Section>

      {report.trake_refine && (
        <MetricTable
          caption={`Có nên tinh chỉnh frame từ video? · ${report.trake_refine.queries} truy vấn tiếng Anh`}
          rows={report.trake_refine.rows}
          rowKey={(row) => row.variant}
          highlight={(row) => row.variant.includes("(mặc định)")}
          columns={[
            { header: "Cách lấy frame", cell: (row) => row.variant },
            { header: "Điểm", numeric: true, cell: (row) => fixed(row.score) },
            { header: "Đúng frame #1", numeric: true, cell: (row) => fixed(row["events@1"]) },
            { header: "Giây/truy vấn", numeric: true, cell: (row) => fixed(row.seconds_per_query, 2) },
          ]}
          note="Tinh chỉnh giải mã đoạn video quanh mỗi sự kiện của 6 video đứng đầu rồi chấm lại từng frame. Đo khi hệ thống còn chỉ dùng SigLIP2, trước khi thêm PE-Core. Nó bị tắt mặc định vì quá chậm và làm điểm giảm."
        />
      )}

      <Section
        title="Vector database"
        description={`Đang dùng ${report.ann.current}, tích vô hướng trên vector trộn. Recall@100: tỉ lệ top-100 của Milvus trùng với top-100 tìm chính xác.`}
      >
        <MetricTable
          caption="Loại index"
          rows={report.ann.rows}
          rowKey={(row) => row.index}
          highlight={(row) => row.index === report.ann.current}
          columns={[
            { header: "Index", cell: (row) => (row.note ? `${row.index} (${row.note})` : row.index) },
            { header: "Recall@100", numeric: true, cell: (row) => fixed(row["recall@100"]) },
            { header: "p50 (ms)", numeric: true, cell: (row) => fixed(row.p50_ms, 2) },
            { header: "p95 (ms)", numeric: true, cell: (row) => fixed(row.p95_ms, 2) },
          ]}
          note={`HNSW (M=${report.ann.hnsw_params.M}, efConstruction=${report.ann.hnsw_params.efConstruction}) được đo trên một bản sao tạm của collection. Với ${report.index.keyframes.toLocaleString("vi-VN")} vector (${report.index.embeddings_mb} MB), FLAT so với từng vector nên cho kết quả chính xác, đổi lại chậm hơn HNSW vài mili giây, không đáng kể so với thời gian mã hóa và dịch câu. HNSW đáng dùng lại khi dữ liệu lên vài trăm nghìn keyframe.`}
        />
      </Section>

      <Section title="Tốc độ và tài nguyên">
        <div className="grid gap-4 lg:grid-cols-2">
          <MetricTable
            caption="Độ trễ"
            rows={latencyRows}
            rowKey={(row) => row.name}
            columns={[
              { header: "Thao tác", cell: (row) => LATENCY_LABELS[row.name] ?? row.name },
              { header: "p50 (ms)", numeric: true, cell: (row: { value: Latency }) => fixed(row.value.p50_ms, 1) },
              { header: "p95 (ms)", numeric: true, cell: (row: { value: Latency }) => fixed(row.value.p95_ms, 1) },
            ]}
          />
          <MetricTable
            caption="Bộ nhớ và thông lượng"
            rows={[
              ...Object.entries(report.memory).map(([name, value]) => ({ name: MEMORY_LABELS[name] ?? name, value: `${fixed(value, 2)} GB` })),
              { name: `Encode ảnh SigLIP2 (batch ${report.throughput.batch_size}, gồm tiền xử lý)`, value: `${report.throughput.image_embedding_per_second} ảnh/giây` },
              ...(report.throughput.pe_image_embedding_per_second
                ? [{ name: "Encode ảnh PE-Core", value: `${report.throughput.pe_image_embedding_per_second} ảnh/giây` }]
                : []),
              {
                name: "Giải mã frame chính xác (PyAV)",
                value: `${report.decoding.pyav_ms_per_frame} ms/frame`,
              },
              ...(report.idle_unload
                ? [
                    {
                      name: `VRAM khi rảnh > ${report.idle_unload.idle_minutes} phút (trước → sau giải phóng)`,
                      value: `${fixed(report.idle_unload.vram_loaded_gb, 2)} → ${fixed(report.idle_unload.vram_idle_gb, 2)} GB`,
                    },
                    {
                      name: "Request đầu tiên sau khi giải phóng (nạp lại model)",
                      value: `${fixed(report.idle_unload.first_request_after_idle_s, 1)} giây`,
                    },
                  ]
                : []),
            ]}
            rowKey={(row) => row.name}
            columns={[
              { header: "Chỉ số", cell: (row) => row.name },
              { header: "Giá trị", numeric: true, cell: (row) => row.value },
            ]}
          />
        </div>
      </Section>

      <Card className="flex flex-wrap items-start gap-x-8 gap-y-3 p-4 text-sm">
        <Cpu className="size-5 text-fg-muted" aria-hidden="true" />
        <dl className="grid flex-1 gap-x-8 gap-y-2 sm:grid-cols-2">
          {[
            ["Model", `${report.model.name} · ${report.model.parameters_m}M tham số · ${report.model.dtype} · ${report.model.embedding_dim} chiều`],
            ...(report.model.second
              ? [[
                  "Model thứ hai",
                  `${report.model.second.name.replace("hf-hub:", "")} · ${report.model.second.parameters_m}M tham số · ${report.model.second.dtype} · ${report.model.second.embedding_dim} chiều · trọng số ${(1 - (report.model.siglip_weight ?? 0.6)).toFixed(1)}`,
                ]]
              : []),
            ["GPU", `${report.hardware.gpu ?? "không có"}${report.hardware.gpu_memory_gb ? ` · ${report.hardware.gpu_memory_gb} GB` : ""}`],
            ["CPU", report.hardware.cpu],
            ["Phần mềm", `Python ${report.hardware.python} · torch ${report.hardware.torch}`],
          ].map(([term, value]) => (
            <div key={term}>
              <dt className="text-xs text-fg-muted">{term}</dt>
              <dd className="[overflow-wrap:anywhere]">{value}</dd>
            </div>
          ))}
        </dl>
        <p className="w-full text-xs text-fg-muted">{report.dataset.description}</p>
      </Card>
    </div>
  );
}
