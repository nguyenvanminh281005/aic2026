# Video Connection Recycling & Frame-Seek — Khả năng cần kiểm tra

Bối cảnh: đã áp dụng cơ chế "mở video → đóng kết nối → nhường slot cho video
khác" (do đọc được trình duyệt giới hạn 6 kết nối/origin), và feature
auto-seek tới đúng vị trí `frame_idx` khi mở video từ 1 frame kết quả search.
Phân tích dựa trên đọc code (`media.py`, `VideoPlayer.tsx`,
`FrameResultRow.tsx`, `TrakeAnswerRow.tsx`, `Modal.tsx`, `search.py`,
`submit-result/page.tsx`, `create-csv/page.tsx`) và kiểm chứng trực tiếp
bằng `curl` tới domain thật — không phải suy đoán.

Chỉ liệt kê khả năng, **chưa sửa code nào**.

---

## Phần 1 — Cơ chế "đóng kết nối để nhường slot cho video khác"

### 🔴 Giả thuyết nền tảng có thể sai — đã verify bằng curl thật

```
$ curl -sS -D - https://be-aic.nvming.id.vn/
HTTP/2 200
server: cloudflare
alt-svc: h3=":443"
```

Domain đi qua Cloudflare proxy và phục vụ **HTTP/2** (thậm chí quảng cáo cả
HTTP/3 qua `alt-svc`). Giới hạn "6 kết nối đồng thời/origin" là đặc tính của
**HTTP/1.1** — với HTTP/2, trình duyệt dùng 1 connection duy nhất, multiplex
hàng trăm stream (Cloudflare mặc định cho phép ~100 concurrent
streams/connection).

**Kết luận:** rất có thể hiện tại không hề bị giới hạn 6 kết nối như đã đọc
được. Triệu chứng quan sát được ("phải đóng mới xem tiếp được") nhiều khả
năng do nguyên nhân khác (xem các mục dưới), và cơ chế "đóng để nhường slot"
đang giải quyết đúng triệu chứng nhưng có thể sai chẩn đoán gốc.

**Cách kiểm chứng:** DevTools → Network → cột **Protocol** của request
`/videos/...` — xem hiện `h2` hay `http/1.1`.

---

### 🟠 Cơ chế "đóng để nhường slot" không bao phủ hết mọi nơi render video

`VideoPlayer` được dùng ở 6 chỗ, nhưng chỉ 3 chỗ bọc trong `<Modal>` (đóng =
unmount hẳn khỏi DOM):

- `FrameResultRow.tsx`, `TrakeAnswerRow.tsx`, `video-summary/page.tsx` → có
  Modal, đóng đúng nghĩa (unmount, giải phóng connection).
- **`submit-result/page.tsx` và `create-csv/page.tsx` render
  `<VideoPlayer>` trực tiếp, KHÔNG có Modal** — đây là các trang mở bằng
  `window.open(...)` ở tab mới (từ nút "Create CSV"/"Submit Result" trong
  `FrameResultRow`). Video ở 2 trang này mount liên tục suốt thời gian tab
  đó còn mở, không "đóng" theo logic đang áp dụng ở tab search.

**Hệ quả:** nếu mở nhiều tab `create-csv`/`submit-result` song song để
duyệt/nộp kết quả (thói quen tự nhiên khi thi), mỗi tab âm thầm giữ 1 slot
kết nối cho đến khi tự đóng tab — làm giảm slot còn lại cho tab search
chính, bất kể cơ chế đóng-mở ở tab search có đúng hay không.

---

### 🟠 `crossOrigin="anonymous"` mới thêm vào `<video>` — có thể phát sinh round-trip thừa

```tsx
<video ... crossOrigin="anonymous" ... />
```

`Range` không nằm trong danh sách header CORS-safelisted → khi có
`crossOrigin`, browser phải gửi **preflight OPTIONS** trước GET có `Range`.
Với thiết kế chủ động cắt nhỏ response (8MB/lần) để mở-đóng nhanh nhiều
video liên tục, mỗi lần mở video mới có thể tốn thêm 1 round-trip OPTIONS
(dù cache preflight 600s mặc định của Starlette CORSMiddleware giảm bớt
phần nào, chưa chắc áp dụng nhất quán cho path khác nhau).

**Cách kiểm chứng:** DevTools xem có request `OPTIONS` đứng trước mỗi GET
`/videos/...` không.

---

### 🟡 `MAX_CHUNK_SLICE = 8MB` khiến 1 video đang phát vẫn liên tục mở request mới

Range không có điểm cuối cụ thể (`bytes=N-`) bị cắt tối đa 8MB/response để
"connection hoàn tất nhanh, tái sử dụng socket" (`media.py`). Nghĩa là ngay
cả 1 video đang phát bình thường (không phải nhiều video cùng lúc) cũng
liên tục tạo request mới mỗi vài giây. Đây có thể là nguồn gốc thật của
cảm giác "cần nhiều kết nối", chứ không hẳn do xem nhiều video song song.

---

### 🟢 Rủi ro thời điểm (race) nhỏ

Đóng modal dựa vào React unmount + gỡ node `<video>` khỏi DOM để trình
duyệt tự hủy kết nối — trình duyệt không đảm bảo hủy ngay lập tức 100%
trong mọi trường hợp. Nếu bấm mở video kế tiếp quá nhanh ngay sau khi đóng,
có xác suất nhỏ kết nối cũ chưa kịp giải phóng. Không nghiêm trọng, chỉ là
biên độ thời gian không đảm bảo tuyệt đối.

---

## Phần 2 — Auto-seek theo `frame_idx`

### 🔴 Bug đáng chú ý nhất: 2 nguồn `fps` khác độ chính xác, frontend luôn chọn nhầm nguồn kém tin cậy hơn

Backend có 2 cách lấy fps khác nhau:

| Nguồn | Logic | Độ tin cậy |
|---|---|---|
| `build_frame_result()` trong `search.py` (gắn vào mọi kết quả search) | Chỉ tra cứu cache JSON tĩnh (`video_metadata.json`), không có thì mặc định cứng `fps = 25.0` | Có thể sai |
| `/video-metadata/{video_name}` endpoint | Tra cache trước, nếu không có thì tự decode video bằng decord để lấy fps thật | Luôn đúng |

Trong `VideoPlayer.tsx`:

```ts
useEffect(() => {
  if (propFps) {                    // luôn true vì search API luôn trả fps
                                     // (kể cả khi là 25.0 fallback)
    setVideoFps(propFps);
    return;                         // bỏ qua việc gọi /video-metadata
                                     // chính xác hơn
  }
  ...
  getVideoMetadata(cleanVideoId)... // code chính xác này gần như
                                     // KHÔNG BAO GIỜ chạy tới
```

Vì `propFps` (lấy từ `frame.fps` trong kết quả search) luôn có giá trị (kể
cả khi giá trị đó chính là fallback sai `25.0`), điều kiện `if (propFps)`
luôn đúng → nhánh gọi API chính xác hơn gần như thành dead code trong mọi
luồng từ search (`FrameResultRow`, `TrakeAnswerRow`, `video-summary`).

**Hệ quả cụ thể:** nếu video có fps thật khác 25 (rất phổ biến: 23.976,
29.97 fps với phim/TV) và file `video_metadata.json` chưa được sinh
ra/chưa deploy đúng chỗ — đã kiểm tra: **file này hiện không tồn tại ở bất
kỳ đâu trong máy**, chỉ có script `scan_video_metadata.py` để tạo nó, chưa
ai chạy hoặc chưa deploy kết quả — thì mọi video đang bị seek sai vị trí
theo công thức `frame_idx / 25`, sai số tăng dần theo frame càng về sau
trong video.

**Cách kiểm chứng:** mở DevTools/UI xem dòng "FPS: ..." hiển thị dưới video
(đã có sẵn trong UI) — nếu thấy toàn `25.00` cho mọi video bất kể nội dung,
gần như chắc chắn đang dùng fallback sai.

---

### 🟡 Vận hành: cache `video_metadata.json` là bước thủ công dễ bị quên

Không có gì tự động chạy `scan_video_metadata.py` khi thêm video mới — nếu
quên chạy lại sau khi dataset đổi, video mới thêm sẽ luôn rơi vào fallback
25fps ở đường `build_frame_result`.

---

### 🟢 Trùng lặp nhẹ, không phải bug

Cả backend (`search.py`) và frontend (`VideoPlayer.tsx: extractFrameIdx`)
đều tự viết regex trích `frame_idx` từ `shot_id` làm phương án dự phòng —
trùng lặp logic nhưng không gây lỗi vì trong thực tế `frame_idx` luôn được
truyền tường minh. `performSeek` được gọi từ 4 chỗ khác nhau
(`onLoadedMetadata`, `onCanPlay`, `onSeeked`, `useEffect`) — có cơ chế
`pendingSeekTimeRef` + ngưỡng `0.04s` để chống lặp, khá rối nhưng không
thấy sai logic rõ ràng.

---

## Việc nên tự kiểm chứng trước khi sửa gì

1. DevTools → Network → cột Protocol của request `/videos/...`: `h2` hay
   `http/1.1`?
2. Có request `OPTIONS` đứng trước mỗi GET video đầu tiên không?
3. Giá trị FPS hiển thị dưới video có luôn là `25.00` không, kể cả với
   video khác fps thật?
4. Có đang mở song song nhiều tab `create-csv`/`submit-result` khi test
   không?
