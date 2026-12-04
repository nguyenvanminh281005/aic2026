import { BenchmarkReport } from "@/types/benchmark";
import { apiClient } from "./client";

export async function getBenchmarkReport(): Promise<BenchmarkReport> {
  const { data } = await apiClient.get<BenchmarkReport>("/api/benchmarks");
  return data;
}
