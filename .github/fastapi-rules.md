# FastAPI & AI Pipeline Guidelines for Video Retrieval Project

## 1. Project Structure & Architecture
- **Framework:** FastAPI (Python 3.10+).
- **Architecture:** Service-Repository Pattern.
- **Media Serving Boundary:** FastAPI chỉ trả metadata và URL media. Không dùng FastAPI để stream/serve MP4 lớn; xem `.github/video-serving-rules.md`.
- **Directory Layout:**
```
backend/
├── app/
│   ├── api/                # Các Router (API Endpoint)
│   │   ├── v1/
│   │   │   ├── endpoints/
│   │   │   │   ├── search.py    # API tìm kiếm
│   │   │   │   └── ingest.py    # API upload/process video (trigger background task)
│   ├── core/               # Cấu hình hệ thống
│   │   ├── config.py       # Env vars, Settings
│   │   └── containers.py   # Dependency Injection (Optional nhưng tốt cho scale)
│   ├── db/                 # Giao tiếp Database
│   │   └── milvus_ops.py   # Wrapper cho Milvus Client
│   ├── models/             # Data Models
│   │   ├── schemas.py      # Pydantic models (Request/Response)
│   │   └── domain.py       # Internal data structures
│   ├── services/           # Business Logic & AI Wrappers
│   │   ├── ai/             # Chứa logic load model AI (Singleton)
│   │   │   ├── base.py     # Base class cho model
│   │   │   ├── siglip.py   # Wrapper cho SigLIP (Vision + Text)
│   │   │   ├── beit3.py    # Wrapper cho BEiT-3 (Captioning/Filter)
│   │   │   ├── ocr.py      # Wrapper cho PaddleOCR
│   │   │   └── asr.py      # Wrapper cho Faster-Whisper
│   │   └── search_logic.py # Logic kết hợp các vector để search
│   └── main.py             # Entry point của FastAPI
├── scripts/                # Scripts chạy độc lập (Offline Processing)
│   ├── prepare_data.py     # Pipeline xử lý video offline
│   └── setup_milvus.py     # Script tạo collection/index lần đầu
├── .env
├── requirements.txt
└── docker-compose.yml
```
- **Async:** Bắt buộc sử dụng `async/await` cho tất cả I/O bound operations (DB, Network).
- **State Management:** Sử dụng `lifespan` context manager để quản lý setup/teardown resources (DB connection, AI Models).
- **Static Media:** Thumbnail/video phải được serve bởi Nginx/Caddy. API không trả local filesystem path thô cho frontend.

## 2. Coding Standards
- **Typing:** Strict type hinting với Python `typing` module.
- **Error Handling:** 
  - Sử dụng custom Exception Handler, không return 500 trơ trọi.
  - Map business exceptions sang HTTP status codes tương ứng.
- **Logging:** 
  - Sử dụng structured logging (e.g., `loguru`, `structlog`) để dễ dàng trace debug.
  - Luôn include `request_id` trong logs.
- **Dependency Injection:** Sử dụng `Depends` của FastAPI để inject Service vào Router.

## 3. AI Pipeline Specifics (Heavy Compute)
- **Model Loading:**
  - Singleton Pattern: Load model AI (SigLIP, PaddleOCR, PhoWhisper) **MỘT LẦN** khi startup trong `lifespan`. Tuyệt đối không load model trong request handler.
  - Sử dụng GPU (CUDA) nếu available, fallback về CPU.
- **Pipeline Flow:**
  1. **Preprocessing:** PySceneDetect tách shot -> Lấy Middle Frame.
  2. **OCR:** PaddleOCR v4 (use `angle_cls=True`, `lang='vi'`). Output: List[Text, BBox, Confidence].
  3. **ASR:** Faster-Whisper (Model: `vinai/PhoWhisper-large`). Output: List[Text, Timestamp].
  4. **Embedding:** SigLIP (`google/siglip-so400m-patch14-384`).

## 4. Parallel Processing & CPU Optimization (Multi-Core Utilization)
*Tận dụng tối đa multi-core CPU cho Video Processing và High Load.*

- **Level 1: Deployment Parallelism (Handling Multiple Requests)**
  - Chạy FastAPI với **Gunicorn** quản lý **Uvicorn workers**.
  - Với API nhẹ không load model lớn: có thể bắt đầu với `workers = num_cores` rồi benchmark.
  - Với process có load AI model/GPU: cẩn thận vì mỗi worker có thể load một bản model riêng, gây đầy RAM/GPU. Ưu tiên 1 API worker + background worker/pipeline riêng, hoặc tách service inference.
  - Command: `gunicorn -w 4 -k uvicorn.workers.UvicornWorker main:app` (giả sử máy 4 cores).
  - *Lợi ích:* Mỗi worker là một process riêng biệt, tránh GIL block giữa các requests khác nhau.
  - Không tăng worker để giải quyết bottleneck video streaming; video phải được tách sang Nginx/Caddy.

- **Level 2: In-Request Parallelism (Blocking Operations)**
  - **Vấn đề:** Các tác vụ AI/Image Processing (OpenCV, PySceneDetect, OCR) thường là CPU-bound và blocking. Nếu chạy trực tiếp trong `async def`, nó sẽ block toàn bộ Event Loop của worker đó.
  - **Giải pháp:** Đẩy tác vụ blocking vào `ProcessPoolExecutor` (cho CPU bound) hoặc `ThreadPoolExecutor` (cho I/O bound blocking).
  - Với tác vụ ingest/video processing dài: ưu tiên background job queue hoặc script offline thay vì giữ request mở lâu.
  - **Implementation:**
    ```python
    import asyncio
    from concurrent.futures import ProcessPoolExecutor

    # Tạo pool global hoặc trong lifespan
    process_pool = ProcessPoolExecutor(max_workers=4)

    async def run_cpu_intensive_task(func, *args):
        loop = asyncio.get_running_loop()
        # Chạy function trong process riêng biệt, giải phóng Event Loop
        return await loop.run_in_executor(process_pool, func, *args)
    ```

- **Level 3: Data Parallelism (Batch Processing)**
  - Khi xử lý 1 video dài, chia nhỏ video thành các đoạn (chunks) và xử lý song song các chunks này bằng `multiprocessing`.
  - Với AI Models: Sử dụng tính năng batch inference của model (nếu có) thay vì loop qua từng item.

## 5. Example Pattern
```python
# GOOD: Non-blocking AI Inference using Executor
from fastapi import APIRouter, UploadFile, Depends
from concurrent.futures import ProcessPoolExecutor
import asyncio

router = APIRouter()
process_pool = ProcessPoolExecutor() # Should be managed in lifespan preferably

def blocking_ai_inference(video_path: str):
    # Heavy CPU work: OpenCV, Model Inference...
    # This runs in a separate process
    result = ai_model.predict(video_path) 
    return result

@router.post("/process-video")
async def process_video(
    video: UploadFile, 
    service: VideoPipelineService = Depends(get_video_service)
):
    # Save upload file temp
    temp_path = await service.save_temp_video(video)
    
    # Offload blocking task to ProcessPool to avoid freezing the API
    loop = asyncio.get_running_loop()
    result = await loop.run_in_executor(process_pool, blocking_ai_inference, temp_path)
    
    return {"status": "success", "data": result}
```

## 6. Video Serving Boundary

- Search endpoint chỉ trả danh sách result gồm `video_id`, `shot_id`, `start_time`, `end_time`, `thumbnail_url`, `video_url`, `score`.
- Không dùng `FileResponse` hoặc `StreamingResponse` cho MP4 trong luồng search/preview thông thường.
- Không đọc video file vào memory trong API.
- Nếu cần auth cho media, dùng signed URL hoặc `X-Accel-Redirect`; FastAPI xác thực, Nginx/Caddy serve file.
- Xem chi tiết tại `.github/video-serving-rules.md`.
