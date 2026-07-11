# Milvus Vector DB Implementation Guidelines

## 1. Configuration
- **Library:** `pymilvus` (phiên bản >= 2.3.0 hỗ trợ Hybrid Search và Scalar Filtering).
- **Connection:** 
  - Sử dụng Singleton connection pool với connection pooling.
  - Tự động reconnect nếu mất kết nối (retry 3 lần, delay 5s).
  - Timeout: connect_timeout=10s, search_timeout=30s.
  - Đóng connection khi shutdown application.

## 2. Schema Design (Multi-Modal)

### Collection: `video_collection`
**Primary Collection cho Video Frames/Shots**

Fields:
- `id` (Int64, Primary Key, AutoID=True): ID tự động tăng.
- `video_source` (VarChar, max_length=512): ID video gốc ổn định (e.g., "L01_V001"), không lưu absolute local path cho client.
- `video_media_key` (VarChar, max_length=512): Relative key/path tới MP4 đã được Nginx/Caddy serve (e.g., "videos/L01_V001.mp4").
- `thumbnail_key` (VarChar, max_length=512): Relative key/path tới thumbnail/keyframe (e.g., "thumbnails/L01_V001/shot_0001.webp").
- `shot_id` (VarChar, max_length=256): ID định danh đoạn shot (e.g., "L01_V001_shot_0001").
- `frame_idx` (Int64): Index của frame trong video (để sắp xếp temporal).
- `start_time` (Float): Giây bắt đầu của shot/frame.
- `end_time` (Float): Giây kết thúc của shot/frame.
- `visual_embedding` (FloatVector, dim=1152): SigLIP visual embedding (ONLY VECTOR FIELD).
- `ocr_text` (VarChar, max_length=8192): Văn bản OCR trích xuất từ frame (full-text).
- `asr_text` (VarChar, max_length=8192): Văn bản ASR (speech-to-text) của đoạn audio tương ứng.
- `detected_objects` (VarChar, max_length=2048): Danh sách objects phát hiện được (JSON string hoặc comma-separated).
- `metadata` (JSON): Metadata bổ sung (ngôn ngữ, chất lượng OCR, confidence scores, etc.).

**Indexing:**
- Enable `enable_dynamic_field=False` để tối ưu performance.
- Partition by `video_source` nếu dataset lớn (>10M vectors).

### Collection: `object_collection` (Optional)
**Collection phụ cho Object Detection results**

Fields:
- `id` (Int64, Primary Key, AutoID=True).
- `frame_id` (Int64): Foreign key tới `video_collection.id`.
- `object_class` (VarChar, max_length=128): Tên class object (e.g., "person", "car").
- `bbox` (VarChar, max_length=256): Bounding box tọa độ (JSON string: "[x1,y1,x2,y2]").
- `confidence` (Float): Confidence score của detection.
- `object_embedding` (FloatVector, dim=512): Object-level embedding (nếu có).

## 3. Indexing Strategy

### Visual Embedding Index (PRIMARY)
```python
{
    "index_type": "HNSW",
    "metric_type": "COSINE",
    "params": {
        "M": 16,              # Số lượng connections (16-64, càng cao càng chính xác nhưng chậm hơn)
        "efConstruction": 200  # Build-time search depth (100-500)
    }
}
```
- **Search params:** `{"ef": 128}` (64-512, trade-off giữa speed và accuracy).

### Scalar Fields Index (Text Matching)
```python
# OCR và ASR text - không dùng vector embedding
{
    "index_type": "INVERTED",  # Full-text search index
    "params": {}
}
```

## 4. Parallel Processing & Optimization (High Throughput)

### 4.1 Batch Insert Strategy (Data Parallelism)
**Vấn đề:** Insert từng record rất chậm do overhead network và I/O.
**Giải pháp:** Batch Insert và Flush định kỳ.

```python
# GOOD: Batch Insert
BATCH_SIZE = 1000

def buffer_and_insert(data_queue):
    buffer = []
    while True:
        item = data_queue.get() 
        if item is None: break # Signal stop
        buffer.append(item)
        
        if len(buffer) >= BATCH_SIZE:
            collection.insert(buffer) # Bulk insert
            buffer = []
    
    if buffer: # Insert remaining items
        collection.insert(buffer)
    collection.flush()
```

### 4.2 Asynchronous Search (Concurrency)
**Vấn đề:** `collection.search()` là blocking call. Khi load cao, API thread sẽ bị block chờ Milvus response.
**Giải pháp:** Sử dụng `AsyncMilvusClient` (nếu có) hoặc wrap trong `ThreadPoolExecutor` để không block Event Loop của FastAPI.

```python
# GOOD: Non-blocking search implementation
from concurrent.futures import ThreadPoolExecutor
import asyncio

# Create a dedicated thread pool for Milvus operations (IO-bound)
milvus_pool = ThreadPoolExecutor(max_workers=10)

async def async_search(collection, vectors, params):
    loop = asyncio.get_running_loop()
    # Run blocking Milvus search in a separate thread
    return await loop.run_in_executor(
        milvus_pool, 
        lambda: collection.search(data=vectors, **params)
    )
```

### 4.3 Parallel Search (Multi-Query)
Nếu cần search nhiều query vectors cùng lúc (ví dụ: search cho list các keyframes của 1 video), gửi tất cả trong 1 request thay vì loop.

```python
# GOOD: Multiple vectors in one search request
query_vectors = [emb1, emb2, emb3]
results = collection.search(
    data=query_vectors, 
    anns_field="visual_embedding", 
    ...
)
# Milvus will process these in parallel internally
```

## 5. Search Implementation Guidelines

### 5.1 Hybrid Search (Visual + Text Matching)
**Use Case:** Tìm kiếm kết hợp hình ảnh và văn bản.

```python
# 1. Vector Search (Visual Similarity) with Filter
search_param_visual = {
    "data": [visual_embedding], 
    "anns_field": "visual_embedding",
    "param": {"metric_type": "COSINE", "params": {"ef": 128}},
    "limit": 50,
    # Filter expression directly in search
    "expr": 'ocr_text like "%hcm%" OR asr_text like "%tin tức%"' 
}
results = collection.search(
    **search_param_visual,
    output_fields=["id", "video_source", "video_media_key", "thumbnail_key", "start_time", "end_time", "ocr_text", "asr_text"],
)
```

### 5.2 Performance Tuning Best Practices
- **Consistency Level:** Set `consistency_level="Eventually"` cho search nhanh nhất nếu chấp nhận delay data mới vài giây.
- **Output Fields:** Chỉ lấy fields cần thiết (e.g., `["id", "video_source", "video_media_key", "thumbnail_key", "start_time", "end_time"]`) thay vì `["*"]` để giảm băng thông network.
- **Partitioning:** Nếu dữ liệu quá lớn, tạo partition theo `year` hoặc `category` và chỉ search trong partition liên quan.

### 5.3 Media URL Boundary

- Milvus chỉ lưu `video_media_key` và `thumbnail_key` dạng relative key/path.
- Backend build `video_url` và `thumbnail_url` từ config public base URL trước khi trả API.
- Không lưu hoặc trả absolute filesystem path như `/mnt/data/...` cho frontend.
- Không lưu base64 thumbnail/video trong Milvus.

## 6. Error Handling & Connection Management
- **Retry Logic:** Luôn wrap search/insert trong block `try-except` với retry logic (sử dụng library `tenacity`).
- **Health Check:** Implement endpoint `/health/milvus` để check connection status định kỳ.
