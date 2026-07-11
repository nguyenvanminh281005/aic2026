# Serve Video Notes

Mấu chốt là không để FastAPI tự gánh video.

## Kiến trúc nên dùng

FastAPI chỉ xử lý API:
- Query vector database.
- Trả danh sách frame/shot.
- Trả `video_id`, `timestamp`, `thumbnail_url`, `video_url`, `duration`, `score`.
- Không stream MP4, không đọc file video lớn trong request handler.

Nginx hoặc Caddy xử lý static media:
- Serve thumbnail.
- Serve video MP4.
- Hỗ trợ HTTP Range request để tua video nhanh.
- Cache static asset bằng header phù hợp.

## Ước lượng tải

Với 5 người, nếu mỗi người mở 1 video preview:

```txt
5 stream x 6 Mbps ~= 30 Mbps
```

Mạng 300 Mbps là dư cho demo/local team, kể cả có hao hụt qua `cloudflared`, miễn là video được encode hợp lý.

## Ưu tiên triển khai

1. Không render nhiều `<video>` trong grid kết quả.
2. Grid chỉ dùng ảnh thumbnail hoặc keyframe.
3. Click frame mới mở video modal/detail panel.
4. Modal chỉ có 1 video active tại một thời điểm.
5. Serve video bằng Nginx/Caddy thay vì FastAPI.
6. Trả URL media từ API, không trả local filesystem path thô cho frontend.
7. Encode MP4 với `+faststart` để video phát sớm khi tải.

## Encode video

```bash
ffmpeg -i input.mp4 \
  -c:v libx264 -preset veryfast -crf 23 \
  -c:a aac -b:a 128k \
  -movflags +faststart \
  output.mp4
```

## Kết luận

Với 5 người dùng: PC local + `cloudflared` ổn. Không cần Go hoặc AWS ngay. Nút thắt cổ chai nên xử lý bằng cách tách static video khỏi FastAPI và tối ưu frontend.
