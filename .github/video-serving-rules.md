# Video Serving & Frontend Playback Rules

Áp dụng cho mọi code liên quan đến search result, preview video, thumbnail, modal player và static media serving.

## 1. Core Principle

- FastAPI không được stream hoặc serve file MP4 lớn trong request handler.
- FastAPI chỉ trả metadata và URL media đã được public qua Nginx/Caddy.
- Nginx/Caddy là lớp duy nhất phục vụ thumbnail, preview image và video file.
- Frontend không được render hàng loạt `<video>` trong grid kết quả.

## 2. API Contract

Search API phải trả dữ liệu đủ để frontend mở đúng video tại timestamp, ví dụ:

```ts
type SearchResultItem = {
  id: string;
  videoId: string;
  shotId: string;
  frameIdx: number;
  startTime: number;
  endTime?: number;
  score: number;
  thumbnailUrl: string;
  videoUrl: string;
  ocrText?: string;
  asrText?: string;
};
```

Quy tắc:
- `thumbnailUrl` và `videoUrl` phải là URL dùng được từ browser.
- Không trả absolute local path như `/mnt/data/...` cho client.
- Không base64-embed thumbnail hoặc video trong JSON response.
- Chỉ trả field frontend cần hiển thị; tránh payload lớn.

## 3. Frontend Search Result Rules

Grid kết quả:
- Chỉ render `<img>` hoặc component image thumbnail.
- Không render `<video>` trong mỗi card.
- Card click sẽ mở modal/detail panel.
- Mỗi card cần có timestamp, score và thông tin ngắn gọn nếu có OCR/ASR match.
- Dùng lazy loading cho thumbnail nếu grid dài.

Modal/detail panel:
- Chỉ có 1 `<video>` active.
- Set `video.currentTime = startTime` khi mở modal hoặc đổi result.
- Dừng/pause video khi đóng modal.
- Không autoplay nhiều video cùng lúc.
- Dùng `preload="metadata"` hoặc `preload="none"` cho video, tùy UX.
- Không fetch blob video qua JavaScript nếu chỉ cần phát video bình thường; để browser stream trực tiếp từ `videoUrl`.

## 4. Static Media Server Rules

Nginx/Caddy phải:
- Serve thư mục media read-only.
- Bật HTTP Range request mặc định để tua MP4.
- Gửi đúng `Content-Type` cho `.mp4`, `.jpg`, `.webp`, `.png`.
- Dùng cache header dài cho media immutable nếu filename có version/hash.
- Không proxy video qua FastAPI trừ trường hợp bắt buộc có auth đặc biệt.

Ví dụ Nginx tối thiểu:

```nginx
location /media/ {
    alias /data/aic2026/media/;
    add_header Accept-Ranges bytes;
    add_header Cache-Control "public, max-age=86400";
    try_files $uri =404;
}
```

## 5. Media Layout Rules

Nên lưu media theo cấu trúc ổn định:

```txt
media/
├── videos/
│   └── L01_V001.mp4
└── thumbnails/
    └── L01_V001/
        ├── shot_000001.webp
        └── shot_000002.webp
```

Backend chỉ lưu relative media key/path trong database, sau đó build URL bằng config:
- `MEDIA_PUBLIC_BASE_URL`, ví dụ `/media`.
- `VIDEO_MEDIA_PREFIX`, ví dụ `/media/videos`.
- `THUMBNAIL_MEDIA_PREFIX`, ví dụ `/media/thumbnails`.

## 6. Encoding Rules

MP4 dùng cho preview/web playback phải:
- H.264 video codec.
- AAC audio codec nếu có audio.
- `-movflags +faststart`.
- Bitrate/CRF vừa phải cho preview.

Command khuyến nghị:

```bash
ffmpeg -i input.mp4 \
  -c:v libx264 -preset veryfast -crf 23 \
  -c:a aac -b:a 128k \
  -movflags +faststart \
  output.mp4
```

Thumbnail nên ưu tiên `.webp` hoặc `.jpg` kích thước vừa đủ cho card UI, không dùng frame PNG dung lượng lớn trong grid.

## 7. Anti-Patterns

Không làm các việc sau:
- `FileResponse(video_path)` cho MP4 search result.
- `StreamingResponse(open(video_path, "rb"))` cho preview thông thường.
- Render 20-100 `<video>` trong một grid.
- Gửi video hoặc thumbnail dạng base64 qua API.
- Để frontend tự ghép local filesystem path.
- Chạy ffmpeg trong request search đồng bộ.
- Load video full file vào memory trước khi trả response.

## 8. When Auth Is Needed

Nếu cần bảo vệ media:
- Ưu tiên signed URL ngắn hạn hoặc internal redirect (`X-Accel-Redirect` với Nginx).
- FastAPI xác thực quyền truy cập rồi trả redirect/internal path.
- Vẫn để Nginx/Caddy đọc file lớn, không để FastAPI stream file.
