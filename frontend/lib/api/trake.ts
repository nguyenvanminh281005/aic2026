import { TrakeSearchRequest, TrakeSearchResponse } from "@/types/trake";
import { apiClient } from "./client";

export async function searchTrake(request: TrakeSearchRequest): Promise<TrakeSearchResponse> {
  const { data } = await apiClient.post<TrakeSearchResponse>("/api/trake/search", request);
  return data;
}
