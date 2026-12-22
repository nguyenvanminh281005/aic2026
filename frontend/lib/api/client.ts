import axios from "axios";

/** Empty by default: requests go to this origin and Next.js proxies /api to the backend. */
export const API_BASE_URL = (process.env.NEXT_PUBLIC_BACKEND_URL || "").replace(/\/+$/, "");

export const apiClient = axios.create({ baseURL: API_BASE_URL || undefined });

export function toErrorMessage(error: unknown): string {
  if (axios.isAxiosError(error)) {
    if (error.response) {
      const { status, headers } = error.response;
      if (status === 429) return `Bạn tìm hơi nhanh. Thử lại sau ${headers["retry-after"] ?? "vài"} giây nhé.`;
      if (status === 503) return "Máy chủ đang bận. Thử lại sau vài giây nhé.";
      const detail = error.response.data?.detail;
      return `Lỗi máy chủ ${status}: ${typeof detail === "string" ? detail : "không rõ nguyên nhân"}`;
    }
    return "Không nhận được phản hồi từ backend. Hãy kiểm tra API đang chạy.";
  }
  return error instanceof Error ? error.message : "Đã có lỗi xảy ra.";
}

/** Resolves a backend media path into a URL the browser can load. */
export const mediaUrl = (path: string) => `${API_BASE_URL}${path}`;
