export interface Latency {
  p50_ms: number;
  p95_ms: number;
  mean_ms: number;
  runs: number;
}

export interface RetrievalMetrics {
  queries: number;
  "recall@1": number;
  "recall@5": number;
  "recall@10": number;
  "recall@50": number;
  "recall@100": number;
  "ndcg@10": number;
  mrr: number;
  "video_recall@10"?: number;
}

/** One set of queries, with a 95% interval per metric in reports since 25/12/2026. */
export interface RetrievalScores extends RetrievalMetrics {
  videos?: number;
  ci95?: Partial<Record<RetrievalMetric, [low: number, high: number]>>;
}

export type RetrievalMetric = Exclude<keyof RetrievalMetrics, "queries">;

export interface RetrievalSetup extends RetrievalScores {
  groups?: Record<string, RetrievalScores>;
}

export interface TrakeScores {
  score: number;
  "video@1": number;
  "events@1": number;
  seconds_per_query: number;
}

export interface Improvement {
  area: string;
  title: string;
  before: number | null;
  after: number;
  unit: string;
  higher_is_better: boolean;
  detail: string;
}

export interface BenchmarkReport {
  generated_at: string;
  hardware: { python: string; torch: string; cpu: string; gpu?: string; gpu_memory_gb?: number };
  model: {
    name: string;
    parameters_m: number;
    dtype: string;
    embedding_dim: number;
    second?: { name: string; parameters_m: number; dtype: string; embedding_dim: number };
    siglip_weight?: number;
  };
  index: { keyframes: number; videos: number; type: string; embeddings_mb: number };
  dataset: { description: string; queries: number; events: number; window_seconds: number };
  retrieval: Record<string, RetrievalSetup>;
  /** When the retrieval scores were refreshed after the rest of the report. */
  retrieval_measured?: { at: string; device: string };
  ann: {
    current: string;
    hnsw_params: Record<string, number>;
    rows: ({ index: string; note: string; ef: number | null; "recall@100": number } & Latency)[];
    brute_force_cpu_latency: Latency;
  };
  trake: ({ variant: string } & Record<string, TrakeScores | string | object>)[];
  trake_refine: {
    queries: number;
    language: string;
    rows: { variant: string; score: number; "events@1": number; seconds_per_query: number }[];
  } | null;
  second_model?: {
    choice: {
      setup: string;
      ndcg_en: number;
      ndcg_vi: number;
      held_out_en: number;
      images_per_s: number | null;
      vram_gb: number;
    }[];
  };
  translation?: {
    model: string;
    weight: number;
    choice: { translator: string; "recall@1": number; "ndcg@10": number; latency_ms: number; vram_gb: number }[];
  };
  idle_unload?: {
    idle_minutes: number;
    vram_loaded_gb: number;
    vram_idle_gb: number;
    first_request_after_idle_s: number;
    models: string[];
  };
  latency: Record<string, Latency>;
  throughput: { image_embedding_per_second: number; pe_image_embedding_per_second?: number; batch_size: number };
  memory: Record<string, number>;
  decoding: { video: string; frames: number; pyav_ms_per_frame: number; decord_ms_per_frame?: number; pixel_identical?: boolean };
  improvements: Improvement[];
}
