# Video Playback Issue — Root Cause Analysis

Triệu chứng: bấm xem video (qua domain host trên Cloudflare) không phát được.
Phân tích dựa trên đọc code (`backend/app/api/v1/endpoints/media.py`,
`backend/app/core/path_utils.py`, `backend/app/main.py`,
`frontend/components/search/VideoPlayer.tsx`, `.github/video-serving-rules.md`)
và kiểm tra trực tiếp byte nhị phân của 12 video mẫu trong dataset.

Xếp theo mức độ chắc chắn — mục 1-4 đã có bằng chứng cụ thể trong code/dữ liệu,
không phải suy đoán.

---

## 🔴 1. Video không phải "faststart" MP4 — `moov atom` nằm ở CUỐI file

**Bằng chứng:** đọc header nhị phân của 12 video mẫu (`L30_V001`, `L26_V036`,
`L26_V031`, `L26_V092`, `L26_V043`, `L26_V095`, `L26_V044`...):

```
ftyp(32B) → free(8B) → mdat(~29-77 MB) → [moov nằm sau, ở cuối file]
```

100% video kiểm tra đều theo pattern này.

**Tại sao gây lỗi:** `moov` chứa bảng chỉ mục frame — trình duyệt bắt buộc
phải tải được `moov` trước khi phát được bất kỳ frame nào. Vì nó nằm ở cuối
file, trình duyệt phải: (1) probe để biết `Content-Length`, (2) gửi Range
request lấy phần đuôi chứa `moov`, (3) mới bắt đầu tải phần đầu để phát.
Qua Cloudflare Tunnel (thêm 1 chặng edge + tunnel), độ trễ round-trip cộng
dồn rõ rệt.

**Chưa có bước xử lý:** pipeline hiện tại không có bước `ffmpeg -movflags
+faststart` nào (chỉ có `fix_h264_mmco.sh` xử lý lỗi codec khác, không liên
quan). Rule `.github/video-serving-rules.md §6` đã ghi rõ yêu cầu này nhưng
**chưa được áp dụng** vào pipeline thật.

---

## 🔴 2. Bug xử lý "suffix range request" — trả sai dữ liệu, không chỉ chậm

**File:** `backend/app/api/v1/endpoints/media.py`, hàm `range_requests_response`

```python
range_str = range_header.replace("bytes=", "")
start_str, end_str = range_str.split("-")
start = int(start_str) if start_str else 0   # ← BUG
end = int(end_str) if end_str else file_size - 1
```

Chuẩn HTTP Range còn có dạng **suffix-range**: `Range: bytes=-500000` nghĩa
là "500000 byte cuối file" — đây chính là cách nhiều player lấy `moov` ở
cuối file (đúng tình huống mục 1). Với input này, `start_str` rỗng nên code
trả về **byte 0 → 500000 (đầu file)** thay vì **(filesize-500000) →
(filesize-1) (cuối file)**.

**Hệ quả:** nếu player dùng suffix-range để lấy `moov` (Safari/AVFoundation
thường làm vậy), server trả **sai hoàn toàn dữ liệu** — player nhận `mdat`
đầu thay vì `moov` cuối → **video load fail hẳn**, không phải "chậm". Khớp
rất sát với triệu chứng "bấm xem không được".

---

## 🟠 3. Vi phạm chính rule mà team tự đặt ra — dấu vết đã từng "vá tạm"

`.github/video-serving-rules.md §1, §7` nói rõ:
- *"FastAPI không được stream hoặc serve file MP4 lớn trong request handler"*
- *"Nginx/Caddy là lớp duy nhất phục vụ video"*
- Anti-pattern liệt kê rõ: *"StreamingResponse(open(video_path, 'rb')) cho preview thông thường"*

Nhưng `media.py` hiện tại chính là `StreamingResponse` trực tiếp từ
FastAPI/Uvicorn — không qua Nginx/Caddy/CDN nào.

**Bằng chứng đã từng gây sự cố:** code có comment tự thêm giới hạn:

```python
# Limit the chunk size to prevent hanging connections and blocking the browser
MAX_CHUNK_SIZE = 5 * 1024 * 1024  # 5 MB
```

→ Ai đó đã từng gặp hiện tượng "hang" và vá bằng cách ép mỗi Range response
tối đa 5MB. Nhưng **nhánh không có `Range` header thì không bị giới hạn
này** (`media.py` dòng ~28-41) — stream nguyên file một lần.

---

## 🟠 4. Event loop bị block bởi chính API search — cùng 1 tiến trình với video streaming

`backend/app/main.py` chạy `uvicorn.run(app, ...)` — **1 process, không
multi-worker**. Trong khi đó `execute_query()` (`search.py`) là `async def`
nhưng gọi **đồng bộ, chặn luồng** GPU inference + Milvus:

```python
async def execute_query(...):
    query_emb = siglip_service.get_text_embedding(...)   # blocking GPU call
    raw_results = milvus_service.client.search(...)       # blocking gRPC call
```

Không có `run_in_executor`/`ThreadPoolExecutor` bọc quanh (dù
`milvus_ops.py` có sẵn `search_vectors()` dùng ThreadPoolExecutor — nhưng
endpoint `search.py` không dùng hàm đó, gọi thẳng `.client.search()`).

**Hệ quả:** khi có ai search cùng lúc bạn đang xem video, event loop đơ
trong lúc GPU chạy inference (vài trăm ms tới vài giây) → chunk video đang
stream dở bị khựng/treo giữa chừng.

---

## 🟡 5. Băng thông upload của máy host qua Cloudflare Tunnel

Backend chạy trên máy lab/GPU workstation (đường dẫn cũ
`/mnt/data/KHTN2023/...`, proxy nội bộ `10.30.x.x`), tunnel ra domain
`be-aic.nvming.id.vn` — không phải server cloud có uplink tốt. Nếu upload
của máy thấp/không ổn định, việc truyền MP4 (29-77MB/file đo thực tế) sẽ
chậm rõ rệt khi có nhiều người xem cùng lúc.

**Cách kiểm tra:** đo tốc độ tải thực tế từ máy ngoài mạng lab:
```bash
curl -o /dev/null -w "%{speed_download}\n" https://be-aic.nvming.id.vn/videos/<id>.mp4
```

## 🟡 6. Cloudflare timeout cho response chưa hoàn tất

Cloudflare Free/Pro có timeout ~100s cho origin response. Nếu combo (video
không faststart + máy host chậm + giới hạn 5MB/chunk) khiến tổng thời gian
tải vượt ngưỡng, Cloudflare sẽ ngắt kết nối giữa chừng (lỗi 524).

---

## 🟢 7. `resolve_video_path()` parse tên file cứng — chỉ lỗi với một số video

**File:** `backend/app/core/path_utils.py`

Hàm parse tên file theo 2 pattern hard-code (`Videos_L21_a_L21_V001.mp4` và
`L30_V008.mp4`). Nếu `videoId` không khớp đúng 1 trong 2 pattern, trả về
`None` → 404 "Video not found". Đây là lỗi cho **một số video cụ thể**,
không phải toàn bộ hệ thống — không liên quan Cloudflare/băng thông.

---

## Cách xác định nhanh nguyên nhân thật (DevTools → Network)

| Quan sát trong DevTools | Nguyên nhân |
|---|---|
| Status 404 | #7 — path resolve sai |
| Status 206 nhưng không phát được / request có `Range: bytes=-N` | #2 — suffix-range bug |
| Request treo lâu rồi timeout (524/502) | #5/#6 — băng thông/tunnel |
| Video phát được nhưng hay khựng khi có search khác chạy | #4 — event loop block |
| Fail y hệt với MỌI video, không phân biệt | #1 + #2 — faststart + suffix-range |

---

## Nên sửa gì trước — thứ tự ưu tiên

### Việc cần làm ngay (fix đúng root cause, không phải vá tạm)

1. **Sửa bug parse suffix-range** trong `range_requests_response`
   (`media.py`) — few dòng code, rủi ro thấp, xác suất fix cao vì đây là
   bug rõ ràng nhất và khớp nhất với "toàn bộ video không xem được".

2. **Re-encode toàn bộ video sang faststart** (`ffmpeg -movflags
   +faststart`, giữ nguyên codec nếu H.264/AAC để tránh tốn thời gian
   transcode) — chạy 1 lần cho cả dataset, xử lý gốc rễ vấn đề #1.
   Nếu không thể re-encode toàn bộ dataset gốc (dung lượng lớn), ít nhất
   nên làm với các video hay được xem/submit nhiều.

3. **Chuyển việc serve video ra khỏi FastAPI**, đúng theo rule dự án đã tự
   đặt: dùng Nginx/Caddy (hoặc Cloudflare R2/object storage + CDN) serve
   file tĩnh, FastAPI chỉ trả metadata + URL. Đây là thay đổi kiến trúc lớn
   hơn nhưng giải quyết dứt điểm #3, #4, #5, #6 cùng lúc — vì lúc đó
   Nginx/CDN lo Range request, connection pooling, và không còn chia sẻ
   process với GPU inference.

### Nếu chưa kịp làm bước 3 ngay, giảm nhẹ tạm thời

4. Offload các lời gọi GPU/Milvus trong `search.py` (`execute_query`,
   `execute_similarity_search`, `get_video_metadata`) qua
   `run_in_executor`/`ThreadPoolExecutor` — dùng luôn `search_vectors()` đã
   có sẵn trong `milvus_ops.py` thay vì gọi `.client.search()` trực tiếp.
   Giảm hẳn tình trạng video khựng khi có search chạy song song (#4).

5. Áp `MAX_CHUNK_SIZE` cho cả nhánh "không có Range header" (hiện chỉ áp
   dụng khi có Range) — tránh trường hợp 1 request full-file chiếm hết
   băng thông upload của tunnel.

### Cần làm để xác nhận, không phải code fix

6. Đo thử băng thông thực tế của máy host qua tunnel (#5) và kiểm tra log
   Cloudflare/cloudflared xem có lỗi 524 hay không — quyết định #5/#6 có
   phải là yếu tố đáng kể hay không trước khi đầu tư thời gian vào đó.

7. Kiểm tra lại `resolve_video_path()` (#7) có đúng với format `video_id`
   thực tế FE đang gửi lên không — nếu chỉ vài video cụ thể lỗi (không phải
   toàn bộ), đây mới là nơi cần sửa, không phải các mục trên.
