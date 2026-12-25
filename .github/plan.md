# Plan: cải tiến demo truy vấn video

Cập nhật: 25/12/2026. File này là nguồn chính cho mọi agent làm tiếp. Đối chiếu với `git log` trước khi tin.

## Mục tiêu

Người dùng tìm ra khoảnh khắc mình cần nhanh hơn, và khách vào demo hiểu ngay nó làm được gì. Demo giữ nhẹ, chạy trên một GPU 16 GB dùng chung. Không đưa lại trang nộp bài DRES.

## Đang làm

- **Đã lên demo thật (22/12):** A2 (gõ không dấu) và tìm theo tiêu đề tin. Commit `9a681fc`, `32228a1`, đã đẩy lên nhánh `minh`, chưa gộp vào `main`. Quay về bản cũ: tag lại image `aic2026-{backend,frontend}:before-limits` (trước khi có giới hạn) hoặc `:before-headlines` thành `latest` rồi `docker compose up -d --no-build`.
- **X18b và X21 đã chấm xong (24/12, 22:06).** Hai model đã nhúng đủ 68.015 frame, kiểm tra đạt. Không còn job thí nghiệm chạy. Chưa thay chỉ mục thật vì 15 câu thi giảm số cảnh đúng ở hạng 1. Chỉ mục cũ giữ nguyên.
- **X02 và X07 đã chấm lại ngày 24/12.** Bộ đầy đủ `x02_testset/drafts_reviewed.jsonl` gồm 120 clip đã soát, 35 bị loại. Chỉ chấm với `X02_DRAFTS=$PWD/data_aic/experiments/x02_testset/drafts_kept.jsonl` từ gốc repo (85 clip, L21 26, L22 26, L24 33). Đã có 488 chuỗi mã hóa gồm cả các câu con và 15 câu thật.
- **Demo đang mở (từ 25/12, chủ project đã duyệt).** Gồm A1–A8, X07, bài giảng L25 (X20). Tunnel đưa ra công khai. Quay lại bản trước A3/A4/A7: tag `aic2026-{backend,frontend}:before-start-page` thành `latest` rồi `docker compose up -d --no-build`.
- **Quay lại bản trước L25.** Tag `aic2026-{backend,frontend}:before-lectures` thành `latest`, rồi `VIDEO_GROUPS=L21,L22,L24 docker compose up -d --no-build`, và xóa các dòng `video_id like "L25%"` trong Milvus `aic2026_fused`. Vector cũ và `fusion_stats.npz` không đổi. Chỉ tắt X07: `SENTENCE_CONTEXT=false`.
- **X19b đã chấm xong (25/12, 10:05), không đạt.** Không đưa vào demo. Không còn job thí nghiệm chạy. Chi tiết ở "X19b".
- **Kiểm tra gần nhất (25/12).** 87 test backend, TypeScript và ESLint đạt. A3, A4, A7 đã thử bằng trình duyệt trên bản riêng, cỡ máy tính và điện thoại.
- **Kế tiếp.** Nhóm A đã xong. Đề xuất, chờ chủ project duyệt: sửa lỗi dịch chữ "lân" (xem "Lỗi dịch chữ lân"). X18b: xem "Chấm lại 15 câu thật".
- `logs/requests/2026-12-25.jsonl` lẫn câu đo: mọi dòng trước khi demo mở lại (khoảng 12:35) và các dòng có `HeadlessChrome`, `curl` hay `Python-urllib` trong `user_agent`.
- Có project khác dùng chung GPU: xem `nvidia-smi` trước mỗi job.

## Tiến độ

| Việc | Trạng thái |
|---|---|
| Tranh luận 3 agent, 2 vòng | Xong 22/12 |
| Nhóm A: sửa demo, không cần GPU | Xong, A1–A8 đã lên demo 25/12 |
| Nhóm B: thí nghiệm | X01, X03, X04 đạt. X05 gần đạt. X02 đã soát xong. X07 đạt sát ngưỡng khi chỉ dùng ảnh, chưa đạt khi cộng OCR. X07 giảm OCR qua bộ kiểm tra mới, đã có trong backend, bật mặc định. X18a, X18b và X21 đã đo, giữ chỉ mục cũ. X19a và X19b không đạt. X20 đạt, đã tích hợp cùng L25 |
| Nhóm C: mở rộng | Mục lục bản tin đã có dữ liệu |

## Hiện trạng đo được (trước các thay đổi ngày 22/12)

Tài liệu tranh luận, script và số thô: `data_aic/experiments/2026-12-22_debate/` (không nằm trong git). File `r1_*.md` là báo cáo, `r2_*.md` là phản biện.

- PE-Core và bước dịch có ích thật: PE-Core tăng R@1 tiếng Anh 11,2 điểm, khoảng tin cậy 95% [6,4; 15,9].
- Bộ test tổng hợp gần hết chỗ đo. Bỏ 22 đích là frame hỏng thì R@10 tiếng Anh đã là 0,984. Bộ này chỉ thấy được mức tăng từ khoảng 7 điểm R@1.
- Tiếng Việt không dấu: R@10 rơi từ 0,898 xuống 0,223, vì `is_vietnamese` (`backend/app/services/translation.py`) chỉ nhận chữ có dấu.
- PE-Core L/14 chỉ đọc 32 token, SigLIP2 64 token. 80/89 câu thi chính thức, sau khi dịch, vượt 32 token.
- 15 câu thật có đích trong index (nhãn từ bài nộp cũ và soát bằng mắt, không chính thức): đúng video trong top 5 ở 14/15 câu. Bộ này chỉ dùng để phát hiện tụt lùi, không đủ để chứng minh cải tiến.
- Khi hạng 1 sai, video đúng vẫn nằm trong 3 hàng đầu ở 61/69 câu tiếng Anh và 66/88 câu tiếng Việt.
- Khởi động nguội 16,7 giây với câu tiếng Việt (đo một lần). README ghi 8 giây.

## Nhóm A: sửa demo, không cần GPU

Cả ba phe đồng ý làm nhóm này trước tính năng mới.

- [x] **A1. Chặn request làm quá tải demo** (`core/traffic.py`). Mỗi người 60 điểm/phút: tìm chữ 1, tìm ảnh 2, TRAKE 5. Tối đa 8 request cùng lúc mỗi người, 4 việc GPU chạy cùng lúc, 24 chờ. TRAKE có hàng riêng, vì 8 đoạn dài không dấu mất tới 12,6 giây. Tắt "refine" (68 giây/câu, điểm 0,695 so với 0,885). Ảnh tối đa 50 megapixel; trình duyệt tự thu nhỏ ảnh quá lớn. Thử tải: một người xả hơn 6.000 request, người khác vẫn tìm trong 0,15 giây (lúc yên 0,02).
- [x] **A2. Tiếng Việt không dấu** (lên demo 22/12). Nhận ra, hiện "Đã hiểu là: …" cho người dùng sửa, tự khôi phục dấu bằng `nrl-ai/vn-diacritic-vit5-base` (X01 đạt). Câu từ khoảng 5 từ: tự làm. Câu ngắn hơn: hiện tối đa 3 gợi ý để bấm. Bộ nhận diện (`services/diacritics.py`) dùng hình dạng âm tiết cộng danh sách từ tiếng Anh: không nhầm câu nào trong 326 câu tiếng Anh, nhận ra 202/206 câu Việt. Gợi ý lấy bằng beam search; đáp án đúng nằm trong 3 gợi ý đầu ở 14/16 cụm thử tay.
- [x] **A3. Phút đầu tiên** (25/12). Trang đầu ghi số video và số giờ, có 6 câu mẫu kèm ảnh (`services/examples.py`). Kết quả câu mẫu tính lúc backend khởi động nên trả lời trong ~1 ms kể cả khi model ngủ, và luôn khớp với kho đang chạy. Trong nhật ký, câu mẫu có `example: true`. Tìm lâu hơn 0,6 giây mà model đang ngủ thì hiện "Đang đánh thức model". Bản dịch đã hiện từ trước.
- [x] **A4. Không mất chỗ** (25/12). Truy vấn tìm kiếm và TRAKE nằm trong URL (`hooks/useUrlSearch.ts`). Back hiện lại kết quả đã có, đúng vị trí cuộn, không gọi lại backend; nhớ 20 lần tìm gần nhất trong tab. Ảnh không nằm được trong URL: Back vẫn được, tải lại trang thì báo chọn lại ảnh. Trên điện thoại form thu thành một dòng.
- [x] **A5. Kết quả dễ đọc, đã sửa cục bộ.** Tên và thời lượng từ `media-info` (103/103 có nhãn và thời lượng, một video chỉ có ngày đăng). Lấy ngày phát bản tin trong tên thay vì ngày đăng có thể muộn một ngày. Giữ mã video để đối chiếu. Có thanh mốc khớp để bấm phát khi có nhiều frame, gộp 10 giây theo tùy chọn, ẩn điểm thô và bộ lọc không dữ liệu trừ bộ lọc đang dùng.
- [x] **A6. Đã sửa cục bộ.** Nhận tối đa 1.000 ký tự, báo lỗi nếu dán quá dài. Đến 500 ký tự xử lý như cũ. Câu dài hơn chia theo khoảng trắng thành đoạn tối đa 96 ký tự, nhúng theo lô, lấy trung bình vector theo độ dài để chỉ cần một lần tìm. OCR vẫn khớp cả câu. Đây là cách đưa phần cuối vào model, không bảo đảm tránh mọi giới hạn token. Bốn câu thi 518–584 ký tự qua API TestClient dùng model thật CPU và kho vector cục bộ đều trả HTTP 200, bản dịch và 10 frame. Chưa có nhãn để kết luận về chất lượng.
- [x] **A8. Chặn tràn RAM khi model ngủ rồi thức** (lên demo 20:35 ngày 22/12, RAM sau lần ngủ đầu 3,5 GB). Thêm `MALLOC_MMAP_THRESHOLD_: "1048576"` vào `environment` của backend trong `docker-compose.yml`. Lý do ở kết quả X04.
- [x] **A7. Trang benchmark** (25/12). Khoảng tin cậy 95% bằng bootstrap theo video, 10.000 lần, và bảng theo nhóm L21/L22/L24. Tính lại bằng `python -m backend.scripts.run_benchmark --retrieval-only --groups L21,L22,L24` (CPU cần trần RAM 12 GB, 8 GB bị dừng giữa chừng). Số lệch tối đa 2/206 câu so với lần đo GPU ngày 4/12 trong README. Báo cáo cũ: `benchmarks/report.before-ci.json`. L25 chưa có trong bộ câu hỏi.

## Nhóm B: thí nghiệm

Quy tắc chung:
- Ngưỡng giữ/bỏ ghi trước khi chạy, không sửa sau khi thấy số.
- Dùng bản dữ liệu riêng trong `data_aic/experiments/`. Không đụng collection Milvus và container đang phục vụ. Muốn đưa kết quả vào demo thì chủ project duyệt trước.
- Job nặng chạy dưới `systemd-run` với `MemoryMax=8G`, không import decord chung với CUDA.
- Trước mỗi job GPU: xem `nvidia-smi`, hỏi nếu có project khác đang dùng.
- VRAM là ước lượng, trừ chỗ có ghi nguồn.

### Chạy được ngay, không chờ thí nghiệm khác

| # | Giả thuyết | Cách làm | Giữ / bỏ | GPU |
|---|---|---|---|---|
| X01 ✅ | Khôi phục dấu cứu được câu không dấu | `nrl-ai/vn-diacritic-vit5-base`; 206 câu bỏ dấu, thêm bản chữ thường không dấu câu | R@10 ≥ 0,80 / < 0,65 | Không |
| X02 ✅ | Có bộ test ít thiên lệch hơn | 120 clip ở thời điểm ngẫu nhiên, không lấy từ keyframe trong index, chia đều L21/L22/L24, bỏ clip mờ trước khi tả. Qwen3.5-9B tả, người sửa. Khóa một nửa làm tập test | Xếp hạng các phương pháp cũ cùng chiều với 15 câu thật / ngược chiều | 6,6 GB (README) |
| X03 ✅ | Tiêu đề tin và chữ trong cảnh cứu câu có tên riêng | OCR 5 bản tin, loại dòng chữ chạy, tìm bằng BM25 có dấu và không dấu; 30 câu có tên riêng. Code cũ ở commit `124fca1` | Cứu ≥ 5 câu và không hại câu thường / không đạt | 2–7 GB |
| X04 ✅ | Giữ trọng số trong RAM giảm thời gian chờ | Chuyển model giữa CPU và GPU thay vì nạp lại từ đĩa, đo 10 lần | < 4 giây / vượt trần RAM 8 GB | 4,6 GB |
| X05 (gần đạt) | Kho gấp 4,6 lần vẫn tìm tốt | Nhúng 151.668 keyframe còn lại trên đĩa, chỉ dùng nội bộ; đo bộ tổng hợp và 7 đích p3 | R@10 giảm ≤ 3 điểm / > 8 điểm. **Kết quả: −2,9 (Anh), −3,4 (Việt)** | ~4 GB, ~90 phút |
| X06 | **Táo bạo:** SigLIP2 hiểu thẳng tiếng Việt, bỏ được bước dịch | LoRA cho text encoder: kéo vector câu Việt có và không dấu về vector câu Anh tương ứng. Cần chọn kho câu song ngữ có giấy phép phù hợp | Không dấu R@10 ≥ 0,80, có dấu không giảm / không đạt | 8–10 GB |

### Làm lại chọn frame và xử lý theo loại video (thêm 24/12)

| # | Giả thuyết | Cách làm | Giữ / bỏ | GPU |
|---|---|---|---|---|
| X18a ✅ | Chọn frame tốt hơn thì tìm tốt hơn | Đo trần trên 120 clip X02, xem kết quả bên dưới | Chỉ để quyết có làm X18b không | Vài phút |
| X18b (đã đo) | Tìm trên frame dày, hiển thị frame gọn | L21/L22: 1 frame/giây, bỏ hình hiệu, frame đang chuyển cảnh, frame đen/trắng. L24: bỏ frame trùng (ngưỡng 0,95 trong 10 giây). Nhúng lại cả hai model, kết quả gộp theo cảnh, mỗi cảnh hiện frame nét nhất. Chỉ mục riêng, không đụng demo | R@10 theo cảnh, câu dài, L21+L22: +8 điểm trở lên, khoảng tin cậy trên 0, và 15 câu thật không tụt / dưới +3 điểm | ~1 giờ |
| X19 (đã thử tên đoàn) | Lân sư rồng tìm được nhờ chữ mô tả, không nhờ thêm frame | Tên đoàn và tên bài từ `media-info` (BM25), cộng chú thích từng cảnh bằng Qwen3.5-9B: màu lân, đạo cụ, động tác, ngày/đêm. Cần câu hỏi do người viết, vì câu X02 của L24 quá chung | Video R@5 L24 +15 điểm / không đạt | 6,6 GB |
| X20 ✅ | Bài giảng tìm bằng chữ trên slide | OCR keyframe L25 (88 video, đã có trên đĩa, 2,5 giây/frame), mỗi slide giữ một frame nhiều chữ nhất. L25 chưa có trong demo và không có file video trên máy | 30 câu theo nội dung slide, video R@5 ≥ 0,8 / < 0,5 | 2–7 GB |

### Dùng bộ X02 đã soát

| # | Giả thuyết | Cách làm | Giữ / bỏ | GPU |
|---|---|---|---|---|
| X07 ✅ | Tách câu + cửa sổ ±30 giây giúp câu nhiều cảnh | Trung bình điểm cả câu và điểm từng câu con; bỏ qua câu đơn. Từ `rt/cpu15.py` | MRR video tăng, khoảng tin cậy trên 0 / không | Không |
| X08 | Cảnh kế tiếp chỉ cộng thưởng nhẹ thì không làm mất câu nào | 0,3 × điểm cao nhất trong 120 giây sau. Từ `probe/prod_r2.py` | R@1 tăng, rơi khỏi top 10 ≤ 2% / không tăng | Không |
| X09 | VLM xếp lại top đầu sửa được hạng 1 | So Qwen3.5-9B (top 20) và Qwen3-VL-Reranker-8B 4-bit (top 50) | R@1 +10 điểm, ≤ 5 giây / không đạt | ~7 GB |
| X10 | Encoder đa ngữ đọc câu dài thay được bước dịch | Qwen3-VL-Embedding-2B, dùng riêng và trộn | R@1 +10 điểm / không đạt | ~5 GB |
| X11 | PE-Core G/14 (72 token) đỡ cắt câu | Nhúng lại 41.658 frame | R@1 +10 điểm / không đạt | 6–8 GB |
| X12 | **Táo bạo:** chú thích cảnh bằng VLM rồi tìm bằng chữ | Qwen3.5-9B, thử 5 video. Không chấm bằng bộ tổng hợp, vì cùng model đã viết đề | R@1 +10 điểm / không đạt | 6,6 GB |
| X13 | **Táo bạo:** "giống cảnh này, nhưng ban đêm" | Cộng/trừ vector chữ vào frame; 40 cặp gán tay | Top 5 hơn tìm chữ ≥ 10 điểm / không hơn | Mã hóa câu |

### Chờ X03 (cần OCR)

| # | Giả thuyết | Cách làm | Giữ / bỏ | GPU |
|---|---|---|---|---|
| X14 | Lời nói tìm được tin mà hình không có | PhoWhisper-large, 5 video, BM25 theo đoạn 30 giây; 30 câu hỏi nội dung | Như X03 | ~4 GB |
| X15 | Tiêu đề đủ để dựng mục lục bản tin | 5 bản tin, 1 frame/giây từ video, so với danh sách tin gán tay | ≥ 80% tin có tiêu đề đúng / < 50% | 2–7 GB |
| X16 | Trích dẫn tiêu đề và lời dẫn đủ trả lời câu hỏi | OCR + ASR trên các câu QA có đích trong index, viết thêm cho đủ 30 | Đáp án nằm trong đoạn trích ≥ 60% / < 40% | Dùng lại X03, X14 |
| X17 | **Táo bạo:** hỏi đáp có trích nguồn | Qwen3.5-9B đọc frame và đoạn trích của X16 | Đúng ≥ 70%, bịa ≤ 5% / kém hơn chỉ trích dẫn | 6,6 GB |

### Kết quả thí nghiệm

**X01, 22/12: đạt.** Chạy lại: `bash data_aic/experiments/x01_diacritics/run.sh` (CPU, khoảng 3 phút).

| Câu tiếng Việt (206 sự kiện) | R@1 | R@5 | R@10 | MRR |
|---|---|---|---|---|
| Có dấu, như hiện nay | 0,573 | 0,845 | 0,898 | 0,682 |
| Không dấu, như hiện nay | 0,102 | 0,184 | 0,223 | 0,147 |
| Không dấu, đã khôi phục | 0,451 | 0,762 | **0,825** | 0,581 |
| Chữ thường, không dấu, không dấu câu, đã khôi phục | 0,447 | 0,748 | **0,830** | 0,574 |

- Vẫn kém câu có dấu 7 điểm R@10, khoảng tin cậy 95% [-11,6; -3,0]. Model đúng 94% âm tiết; lỗi hay gặp là "gần" thành "gắn", "cảnh" thành "cánh". Vì vậy phải hiện câu đã khôi phục cho người dùng sửa.
- Độ trễ 475 ms/câu trên CPU, đo lúc máy đang bận. Trên GPU chưa đo.
- Nhận diện theo hình dạng âm tiết: đủ câu thì đúng 204/206 câu Việt và không nhầm câu Anh nào; 3 từ đầu còn nhầm 2/206, 1 từ đầu nhầm 94/206. Đếm từ thì chỉ nhầm địa danh, nhưng bỏ sót 7/20 cụm Việt ngắn.
- Bản `vn-diacritic-small` chưa thử được: repo không có `tokenizer.json`.

**X02 và X07, 24/12, bộ đã soát.** Câu ban đầu do Qwen3.5-9B tả từ 4 ảnh của clip, sau đó người dùng soát. 85 clip thuộc 75 video. Số liệu ở `x02_testset/eval_kept.log`, `ranks_kept.json`. Chỉ so tìm theo hình ảnh, chưa cộng điểm OCR tiêu đề của demo.

| Câu dài (trung vị 42 từ) | Video R@1 | Frame R@10 | Trên 15 câu thật, video R@1 |
|---|---|---|---|
| Không dịch | 0,294 | 0,329 | 0,400 |
| Tách câu, lấy điểm cao nhất | 0,459 | 0,518 | 0,400 |
| Chỉ tìm cả câu | 0,565 | 0,541 | 0,667 |
| Cả câu + cửa sổ ±30 giây (X07) | 0,647 | 0,647 | 0,667 |

- X02 tái hiện được việc tách câu rồi lấy max làm giảm video R@1, giống 15 câu thật. Câu ngắn tiếng Việt có frame R@10 0,494, riêng L24 chỉ 0,091.
- **X07 đạt sát ngưỡng trên 85 clip** với chỉ mục cũ. MRR video 0,675 → 0,732, chênh +0,058, khoảng tin cậy 95% [+0,002, +0,116] (bootstrap theo cặp 20.000 lần, seed 0). Riêng 44 clip test 0,644 → 0,721, khoảng tin cậy vẫn chứa 0. Trên 15 câu thật, video R@5 vẫn 14/15, MRR 0,755 → 0,769. Chưa bật trên demo.

### X07 trong backend, 25/12

`services/sentence_context.py`, công tắc `SENTENCE_CONTEXT`. Quy cách và script: `data_aic/experiments/x07_backend/`. Câu một ý vẫn đi qua Milvus như cũ. Câu từ hai ý trở lên tính điểm trên ma trận vector giữ trong RAM backend.

| 227 câu nhiều ý | Ảnh đầu bảng trùng bản đủ điểm, trung bình / thấp nhất | Câu có nhãn bị mất (trên 127) | Tìm và xếp hạng, p95 |
|---|---|---|---|
| Milvus top 500 mỗi ý | 0,862 / 0,06 | 3 | 25 ms |
| Milvus top 2.000 | 0,957 / 0,53 | 1 | 166 ms |
| Milvus top 5.000 | 0,988 / 0,61 | 0 | 205 ms |
| Ma trận trong RAM (đang dùng) | 1 / 1, đúng cả thứ tự top 100 | 0 | 25 ms |

- **Bỏ cách gộp top K của Milvus**: không mức K nào đạt cả ba ngưỡng đã ghi trước. Đổi lại tốn thêm ~363 MB RAM. Kho 193.000 frame sẽ cần ~1,7 GB, lúc đó xem lại.
- Qua HTTP (`http.sh true|false CỔNG`), tắt → bật. 15 câu thật: video hạng 1 giữ 11, top 5 14 → 15, frame top 10 giữ 14. 32 câu mới: video hạng 1 24 → 29, top 5 31 → 32, frame top 10 29 → 31. Câu không dấu, câu 573 ký tự và câu tiếng Anh đều chạy.
- Đỉnh RAM của server CPU 4.635 → 5.199 MiB. Trong container GPU, sau cả 305 câu ở mục X20, backend dùng 2,7 GB trên giới hạn 8 GB.
- Tối đa 12 ý mỗi câu, nhiều hơn thì ghép các ý liền nhau.

### X20: chữ trên slide bài giảng, 25/12

`data_aic/experiments/x20_slides/`. 88 video L25, 65.150 frame gom còn 2.456 slide, 3.307 ảnh OCR trên CPU mất khoảng 31 phút. Tìm trong kho 191 video. Câu do Claude viết từ ảnh ở mốc ngẫu nhiên, khóa trước khi chấm.

| | Video hạng 1 | Video top 5 | Đúng slide trong top 10, mỗi slide một kết quả |
|---|---|---|---|
| 29 câu đầu, chỉ hình ảnh | 10 | 22 | |
| 29 câu đầu, cách chốt trước (ngưỡng tiêu đề tin, trọng số 3) | 12 | 23 | |
| 29 câu đầu, bỏ ngưỡng, trọng số 15 (chọn sau khi xem số) | 22 | 28 | 24 |
| **19 câu mới**, chỉ hình ảnh | 10 | 16 | |
| **19 câu mới**, bỏ ngưỡng, trọng số 15 (đã khóa) | 17 | 19 | 16 |

- Cách chốt đầu tiên hụt ngưỡng 0,8 (0,793), vì ngưỡng khớp của tiêu đề tin chặn mất 10/29 câu. OCR hay rụng nguyên âm có dấu ("rng đc dng").
- Câu cũ của demo (15 câu thật, 32 câu nhiều ý, 85 câu dài, 85 câu ngắn, 40 câu tiêu đề): không câu nào mất video top 5 vì L25, đã kiểm tra lại trong container (`x20_slides/pushed_out.py`).
- Muốn đưa lên phải gộp mỗi slide thành một kết quả. Để nguyên frame thì một slide chiếm hết chỗ, đúng slide trong 10 frame đầu chỉ 7/19.
- **Đã tích hợp.** `scripts/build_slides.py` tạo `text/slides.json` (2.215 slide có chữ), `services/slides.py` tìm bằng BM25, mỗi slide một dòng trong Milvus, nạp bằng `index_milvus --groups L25 --add` (giữ thống kê cũ). Kho 41.658 → 43.873 frame. Bấm phát sẽ bắt đầu từ đầu slide (`play_from`).
- Kết quả qua API của container GPU, đủ L25, X07 bật (`x20_slides/http_all.py`):

| Bộ | Video hạng 1 | Video top 5 | Đúng cảnh hoặc slide trong top 10 |
|---|---|---|---|
| 29 câu bài giảng đầu | 21 | 28 | 24 |
| 19 câu bài giảng mới | 17 | 19 | 16 |
| 15 câu thật | 11 | 15 | 14 |
| 32 câu nhiều ý | 29 | 32 | 31 |
| 85 câu X02 dài | 55 | 70 | 55 |
| 85 câu X02 ngắn | 38 | 61 | 41 |
| 40 câu tiêu đề tin | 34 | 39 | 37 |

- Giới hạn: người viết câu nhìn thấy slide, khách thật có thể dùng từ khác. Công thức và ký hiệu OCR kém.

### Chấm lại 15 câu thật cho X18b, 25/12

`x18_keyframes/wrong_time.py`, `pool.py`, `pool_score.py`. Xem ảnh của ba câu "sai thời điểm": Dung-6 và Dung-7 là cùng một cảnh được bản tin chiếu hai lần, Dung-4 là cảnh khác vẫn thấy người trong chai. Nhãn ±15 giây quanh một mốc coi những kết quả này là sai.

Gộp 3 cảnh đầu của bốn cách, xáo trộn, che tên cách, Claude chấm bằng mắt rồi mới tính lại. Có cộng tiêu đề tin như demo, L24 giữ frame cũ. Riêng Dung-4, 6, 7 đã lộ tên cách trước khi chấm.

| 15 câu thật, đúng cảnh hạng 1 | Nhãn cũ | Nhãn cũ + chấm ảnh |
|---|---|---|
| Chỉ mục cũ | 9 | 10 |
| Chỉ mục cũ + X07 | 10 | 11 |
| Frame dày | 7 | 9 |
| Frame dày + X07 | 8 | 10 |

- Khoảng một nửa mức tụt là do nhãn hẹp. Phần còn lại là một câu (xóc đĩa, `pool.json` câu 6). Top 3 bằng nhau, 12/15 ở cả bốn cách.
- **Vẫn chưa thay chỉ mục**, vì điều kiện "không tụt trên 15 câu thật" vẫn hụt một câu. Lợi trên 52 bản tin (+11,5 điểm R@10) thì vẫn đúng. Từ nay chấm theo cảnh nên nhận mọi lần chiếu lại của cùng một cảnh.

### X19a thử theo tên đoàn, 24/12

`data_aic/experiments/x19_lion/README.md` và `protocol.md`. Cộng điểm BM25 có điều kiện từ tiêu đề 43 video lân làm video top 5 trên 33 câu dài giảm 21 → 20, chỉ còn 19 nếu yêu cầu xuất hiện trong 100 frame trả về. Câu thật Tan-2 có 100/100 kết quả từ cùng một video sai vì khớp nhầm sau khi bỏ dấu. Biến thể chỉ cộng cho một frame và yêu cầu cụm ba âm tiết không kích hoạt lần nào trên 310 câu. Không dùng mức tăng 11 → 37/37 của câu tổng hợp viết từ chính tiêu đề để ra quyết định. Không triển khai.

### X19b: mô tả từng cảnh video lân, 25/12

Qwen3.5-9B mô tả 1.834 cảnh 12 giây của L24, tìm bằng BM25 rồi cộng vào điểm của demo. 32 câu và script chấm khóa trước khi có đủ mô tả. `x19_lion/scenes/`.

| Video top 5 | Demo | Thêm mô tả, trọng số 2 |
|---|---|---|
| 32 câu về lân | 22 | 24 |
| Riêng 16 câu không dùng để chọn trọng số | 11 | 12 |
| 15 câu thật | 15 | 15 |
| 85 câu X02 dài | 70 | 74 |
| 85 câu X02 ngắn | 61 | 59 |

- **Bỏ:** tăng 6,2 điểm, ngưỡng là 15, và câu ngắn mất 3 câu. Giữ `captions.jsonl` để dùng lại nếu cần.

### Lỗi dịch chữ "lân", 25/12

envit5 dịch "lân" thành "phosphor" (phốt pho), "horse", "knight"… 27/30 câu có chữ "lân" của X19b bị mất hẳn nghĩa con lân trong bản dịch. Viết "múa lân" thì dịch đúng "lion dance". Có thể là nguyên nhân chính khiến tìm lân yếu, chưa đo. Hướng thử: thay "lân" bằng "con lân múa" trước khi dịch khi câu nói về lân, chấm trên 32 câu X19b (đã khóa) và các bộ cũ.

### A5 thử gộp mốc thời gian trong hàng kết quả

Trước khi đo, giữ nguyên top 100 frame theo điểm và thứ tự video. Với mỗi hàng, lấy lần lượt frame tốt nhất còn cách các mốc đã giữ ít nhất 10 giây. Đo số câu thấy đích ở 4 ảnh đầu của 5 hàng đầu, so với thứ tự hiện tại. Chỉ mặc định gộp khi tăng trên 85 câu dài và không mất câu nào trên 15 câu thật. Nếu có mất, chỉ cân nhắc tùy chọn. Không xóa frame trong chỉ mục.

Kết quả 47 → 45/85 (2 được, 4 mất) trên câu dài, 13 → 13/15 trên câu thật. Vì vậy mặc định giữ nguyên danh sách. Tái lập trong `data_aic/experiments/x07_validation/` với `bash job.sh cards` và `bash job.sh long_prompts` cho A6.

### X07 kiểm tra độc lập trên các chủ đề dễ nhầm

Chốt trước khi chấm. Tối thiểu 24 câu nhiều ý do một agent viết từ cảnh bản tin, chưa xem hạng. So phương án chỉ cộng tiêu đề ở nhánh cả câu với tìm cả câu + 3 × OCR như demo. Hai đối chứng là X07 không OCR và X07 đủ điểm OCR. Đích ±15 giây, kiểm tra thêm ±5 giây. Không chấp nhận giảm số trúng ở video top 5 hoặc frame top 10 trên cả bộ mới, nhóm có tách và khớp OCR, và 15 câu thật. Báo từng trường hợp rơi, khoảng tin cậy theo video và phân nhóm khớp đúng hoặc nhầm tiêu đề. Một tập nhỏ có yếu tố gợi ý từ tiêu đề chỉ dùng phát hiện lỗi, chưa đủ để duyệt demo.

**Kết quả 24/12.** Bản giảm OCR đạt kiểm tra trên tập này. Không mất câu nào ở hai ngưỡng đã chốt, kể cả khi giới hạn video trong 100 frame trả về. Trên 15 câu thật, video top 5 tăng 14 → 15, frame top 10 giữ 14. Chỉ số 4 ảnh đầu trong 5 hàng đầu tăng 13 → 14.

| 32 câu mới | Video hạng 1 | Video top 5 | Frame top 10 (±15 s) | Frame top 10 (±5 s) | 4 ảnh đầu trong 5 hàng đầu |
|---|---|---|---|---|---|
| Cả câu + OCR như demo | 24 | 31 | 29 | 26 | 28 |
| X07 giảm OCR | 29 | 32 | 31 | 30 | 31 |
| X07 đủ OCR | 27 | 32 | 30 | 29 | 30 |
| X07 không OCR | 24 | 30 | 29 | 27 | 29 |

- MRR video tăng 0,099, khoảng tin cậy 95% [+0,0365, +0,1771] theo video. Hạng 1 thêm 5 câu, không mất câu nào (McNemar hai phía p=0,0625). 18 câu khớp OCR, trong đó 4 chỉ trùng thời điểm đích, 5 chỉ trùng nơi khác, 9 trùng cả hai. Trên 18 câu này, video top 5 17 → 18, frame top 10 16 → 17. Bản đủ OCR làm mất B01 (hạng 4 → 11), giống lỗi ở câu tai nạn cũ.
- Giới hạn bằng chứng. 32 câu của 32 video do agent viết từ ảnh sau khi thấy tiêu đề, chưa xem hạng. B26 và B29 có thể cùng sự kiện. 8/44 clip test X02 cùng video với dev. Với 36 clip còn lại, MRR video của X07 giảm OCR tăng 0,068 nhưng khoảng tin cậy vẫn chứa 0. Chưa đủ để mặc định bật.
- Tái lập CPU từ `data_aic/experiments/x07_validation/` bằng `bash job.sh score`. Câu đã khóa ở `../x07_blind/queries.jsonl`, cách chọn ở README cùng thư mục. Hạng từng câu, dấu kiểm SHA256 và báo cáo ở `scores.json`, `score.log`. Các thư mục thí nghiệm nằm ngoài git.

### X07 kết hợp tiêu đề OCR, 24/12

So sánh với tìm cả câu có cộng điểm tiêu đề như demo. Cả hai dùng cùng thống kê fusion, 41.658 frame của 103 video và 1.484 tiêu đề. X07 lấy trung bình giữa điểm cả câu và điểm các ý. Mỗi ý lấy điểm cao nhất trong ±30 giây cùng video. Chỉ xử lý khi có ít nhất hai ý. Tiêu chí đặt trước là MRR video trên 85 câu dài tăng với cận dưới 95% trên 0, đồng thời không làm câu thật nào rơi khỏi top 5 video hoặc top 10 frame.

| Kết quả | Cả câu + OCR | Tách ý, cộng OCR sau khi lấy trung bình | Tách ý, chỉ cộng OCR vào phần cả câu (thăm dò) |
|---|---|---|---|
| Video hạng 1, 85 câu dài | 48 | 55 | 55 |
| Video top 5, 85 câu dài | 68 | 70 | 70 |
| Frame top 10, 85 câu dài | 46 | 55 | 55 |
| Video hạng 1, 15 câu thật | 11 | 12 | 11 |
| Video top 5, 15 câu thật | 14 | 14 | 15 |
| Frame hạng 1, 15 câu thật | 9 | 11 | 10 |
| Frame top 10, 15 câu thật | 14 | 13 | 14 |
| Video hạng 1, 40 câu theo tiêu đề | 34 | 34 | 34 |

- **Cách chính chưa đạt.** MRR video 0,6740 → 0,7312, chênh +0,0572 với khoảng 95% [+0,0012, +0,1156] (20.000 mẫu bootstrap theo cặp, seed 0). Riêng 44 câu test, khoảng [-0,0024, +0,1618]. Câu thật về tai nạn xe máy khớp tiêu đề của ba video khác, đẩy frame đúng từ hạng 10 xuống 21. Tìm theo hình ảnh có tách ý mà chưa cộng OCR thì frame này ở hạng 5.
- **Thăm dò sau khi thấy lỗi.** Chỉ cộng OCR vào phần cả câu trước khi lấy trung bình, tương đương hệ số 1,5 thay vì 3 cho câu được tách. Câu tai nạn lên hạng 7, video lên hạng 4. Câu xóc đĩa vẫn hạng 2 thay vì hạng 1 như cách chính. Chỉ 10 câu vừa tách vừa khớp tiêu đề (3/85 câu dài, 6/15 câu thật, 1/40 câu theo tiêu đề). Chỉ cần chạy lại 10 câu này để kiểm tra thay đổi trên GPU. Chưa có bằng chứng độc lập để bật.
- **Tách theo nhóm.** 52 bản tin có video top 5 tăng 47 → 50 và frame top 10 tăng 39 → 46. L24 có video top 5 giảm 21 → 20 (3 vào, 4 rơi) và frame top 10 tăng 7 → 9. Cả 85 câu ngắn tiếng Việt và 85 câu ngắn tiếng Anh giữ nguyên vì không tách. Không dùng nhãn nhóm video đích để chọn cách tìm.

**Độ trễ và kiểm tra.** Hai lượt 310 câu khớp toàn bộ hạng video và frame, có và không có OCR. Đo riêng 85 câu dài mỗi lượt, model đã nạp, xóa cache dịch trước từng phương án, đảo thứ tự chạy theo câu. Trung vị 219 → 264 ms, p95 307 → 376 ms. Trung vị chênh lệch theo cặp +42,3 ms. Riêng xếp hạng CPU 7,46 → 12,40 ms. Bao gồm dịch và mã hóa trên GPU, tìm chính xác trên ma trận cục bộ và lấy top 100, chưa gồm HTTP hay Milvus. Bộ nhớ GPU đỉnh do PyTorch cấp 4.268 MiB. Không đo riêng độ trễ của phương án thăm dò.

Tái lập trong `data_aic/experiments/x07_headlines/` bằng Python môi trường `aic`. `bash run.sh check` đối chiếu top 100 và điểm với mã Retrieval trên 60 câu, kiểm tra cực đại cả 41.658 cửa sổ. `bash run.sh cached` tái hiện hạng X02 từ các vector đã lưu. `bash run.sh live` dịch và mã hóa theo từng yêu cầu trên GPU. Lưu lượt đầu thành `live_first.json` trước khi chạy lượt hai rồi dùng `python verify.py`. `bash run.sh probe_gpu` kiểm tra thay đổi cho 10 câu liên quan. Xem `verification.txt`, `report_live.txt` và `report_probe_gpu.txt`, báo cáo tạo bằng `python report.py live` hoặc `python report.py probe_gpu`. Lượt đầu script shell báo lỗi sau khi ghi đủ kết quả vì file đang chạy bị sửa. Đã kiểm tra cú pháp, chạy lại thành công và đối chiếu từng câu.

**X03, 22/12: đạt, nhưng câu hỏi thử sinh từ chính tiêu đề nên là mức cận trên.** PP-OCRv6 dò dải tiêu đề của cả 60 bản tin L21/L22 trong khoảng 3 phút, ra 1.489 tiêu đề, khoảng 25 mỗi bản. Chữ bị rụng dấu nên tìm bằng BM25 trên chữ đã bỏ dấu; Qwen3.5-9B đọc lại đúng dấu để hiển thị, còn sai lẻ tẻ.

| 40 câu hỏi theo tin | Video R@1 | Video R@5 | Frame R@10 |
|---|---|---|---|
| Chỉ hình ảnh, như hiện nay | 0,500 | 0,800 | 0,675 |
| Thêm tiêu đề, trọng số 6 | 0,825 | 0,975 | 0,900 |

- Không câu nào rơi khỏi top 5 ở X02 (câu ngắn, câu dài) và 15 câu thật, với cả ba trọng số đã thử (3, 6, 10).
- **Câu thật "xóc đĩa": hạng 21 → 2 (X03b).** Lúc đầu không cứu được, vì điểm khớp chia cho cả câu hỏi dài. Thêm quy tắc: câu hỏi nhắc tới ít nhất 35% nội dung tiêu đề và trùng ít nhất 2 từ ghép. Ngưỡng chọn trên nửa dev của X02, nhưng tôi đã biết trước ca này khi thiết kế, nên đây không phải bằng chứng độc lập.
- Trọng số chốt là 3 (so 2, 3, 4, 6). Đo qua API bản xem trước (`x03_ocr/e2e.py`): 15 câu thật, video R@1 0,667 → 0,733; 40 câu theo tin 0,500 → 0,850; câu ngắn X02 0,375 → 0,383; câu dài X02 giữ nguyên. Một câu thật tụt từ hạng 5 xuống 7.
- Lưu ý: một số "tiêu đề" thật ra là bảng tên người được phỏng vấn. Vẫn có ích khi tìm theo tên, nhưng hiện trên thẻ thì hơi lạ.

**X04, 22/12: đạt bằng cách đơn giản hơn dự tính, và lộ ra một lỗi.**
- Lỗi: mỗi lần model ngủ rồi nạp lại, RAM tăng vì phân mảnh. Mô phỏng đúng cách demo đang chạy thì tiến trình bị giết vì vượt 8 GB. Container đang chạy có đỉnh 8,4 GB dù mới nạp lại 2 lần, trần của nó cũng là 8 GB.
- Cách sửa: biến môi trường ở A8. RAM đứng ở 3,6 GB qua 8 vòng, đánh thức mất 1,5 giây (trung vị, khi file model còn trong bộ đệm đĩa).
- Kiểm trên demo thật, hai vòng ngủ rồi thức: RAM giữ nguyên 3,48 GB, không khởi động lại. Nhưng câu tiếng Việt đầu tiên sau khi thức mất 10,7 và 3,6 giây, chậm hơn số 1,5 giây ở trên. Lúc đó X05 đang chiếm GPU và ổ đĩa; đo lại khi máy rảnh trước khi kết luận.
- Lần nạp đầu tiên sau khi khởi động vẫn mất 12–15 giây. Nên nạp sẵn một lần lúc khởi động.
- Bỏ cách "đỗ" thêm SigLIP2 và model dịch trong RAM: nhanh hơn 1 giây nhưng tốn thêm 2,8 GB RAM.

### X18a: frame hiện tại sai ở đâu (24/12)

Script và số thô: `data_aic/experiments/x18_keyframes/` (`run.sh decode|siglip2|pe_core|score`, `diagnose.py`, `gap.py`).

- **Bản tin bị cắt quá thưa.** 22–23% thời lượng L21/L22 nằm trong khoảng trống trên 10 giây. Logic cũ chỉ lưu frame mới khi độ giống SigLIP2 so với frame lưu gần nhất xuống dưới 0,85, và luôn lưu frame đầu mỗi cảnh, nên dính cả frame đang chuyển cảnh.
- **L24 bị cắt quá dày.** Có thêm frame cố định mỗi 1,25 giây; 95% frame gần như trùng một frame trước đó trong 10 giây. Bỏ trùng ở ngưỡng 0,95: 19.131 → 4.367 frame, điểm không đổi rõ rệt.
- **Intro đầu giờ đã được bỏ** (L21 14 giây, L22 8 giây), nhưng hình hiệu và trường quay lặp lại giữa bản tin vẫn còn, 9–10% số frame. Bỏ chúng không làm điểm thay đổi rõ rệt, chỉ làm kết quả sạch hơn.

| R@10 theo cảnh, câu dài | L21 | L22 | L24 | Cả 120 clip |
|---|---|---|---|---|
| Frame hiện nay | 0,675 | 0,575 | 0,200 | 0,483 |
| Bỏ trùng 0,95 | 0,700 | 0,550 | 0,175 | 0,475 |
| Trần khi có 1 frame/giây | 0,875 | 0,875 | 0,250 | 0,667 (+0,183 [+0,117; +0,250]) |

- Lợi tập trung ở clip chỉ có 0–2 keyframe: 0,394 → 0,818 (33 clip bản tin). Clip có từ 5 keyframe: 0,857 → 0,952.
- Đây là **trần lạc quan**: chỉ clip đích được thêm frame, video khác giữ nguyên; câu là bản nháp do model viết từ 4 frame trong chính clip. X18b mới là phép đo công bằng.
- L24 gần như không lợi: thêm frame không giúp, vì các tiết mục trông giống nhau. Cần thông tin khác (X19).
- Lỗi gặp phải: giải mã video và chạy CUDA trong cùng tiến trình bị khóa chết một lần. Tách giải mã ra tiến trình riêng.

### X18b, 24/12, kết quả trên 85 clip đã soát và 15 câu thật

Chấm ngoại tuyến trên toàn bộ 103 video. Mỗi giây bản tin xét 5 frame, loại hai frame biến động mạnh nhất, lấy frame nét nhất còn lại. Bỏ 35 frame có độ lệch chuẩn mức xám dưới 12, còn 67.980 frame bản tin. L24 giảm từ 19.131 xuống 4.367 frame. Tổng chỉ mục 41.658 → 72.347. Chưa cộng điểm OCR tiêu đề.

| Câu dài, đúng cảnh trong top 10 | Bản tin /52 | L24 /33 | 15 câu thật, cảnh hạng 1 | 15 câu thật, cảnh top 10 |
|---|---|---|---|---|
| Chỉ mục cũ | 40 | 7 | 9 | 13 |
| X18b (bản tin dày, L24 bỏ trùng) | 46 | 7 | 6 | 13 |
| X18b và bỏ hình lặp giữa các bản tin | 45 | 7 | 6 | 13 |
| Chỉ mục cũ + X07 | 47 | 13 | 9 | 13 |
| X18b + X07 | 51 | 8 | 7 | 13 |
| Bản tin dày, giữ L24 cũ + X07 | 51 | 10 | 8 | 13 |

- **Chưa thay chỉ mục.** X18b vượt ngưỡng +8 điểm trên 52 bản tin, từ 76,9% lên 88,5% (+11,5 điểm, khoảng tin cậy 95% [+3,8, +21,2], 6 thắng, 0 thua). L21 21 → 25, L22 19 → 21. Riêng 26 bản tin phần test 21 → 23, khoảng [+0,0, +19,2]. L24 có 2 thắng, 2 thua.
- Trên 15 câu thật, video R@1 vẫn 10/15, R@5 vẫn 14/15, nhưng MRR cảnh 0,684 → 0,566. Cả ba câu mất hạng 1 vẫn đúng video, sai thời điểm so với nhãn ±15 giây. Dung-4 và Dung-6 rơi xuống hạng 2, Dung-7 xuống hạng 5. Thử bổ sung frame mới mà giữ toàn bộ frame cũ (109.491 frame) vẫn chỉ 6/15 cảnh đúng hạng 1. Các nhãn này không chính thức.
- **Chọn ảnh đại diện theo câu tìm.** Chỉ số cảnh đếm số đoạn 10 giây khác nhau có điểm cao hơn frame đúng tốt nhất. Khi thực sự chỉ chọn 1 ảnh mỗi đoạn, trong 52 câu bản tin, X18b hiển thị đúng 44 nếu chọn ảnh khớp nhất và 37 nếu chọn ảnh nét nhất. X18b + X07 tương ứng 49 và 42. Không coi 51/52 là số ảnh hiển thị đúng.
- **Không xóa hàng loạt frame lặp.** Bỏ 13.593 frame lặp làm mất một câu bản tin trong top 10. Giữ L24 gốc vì bỏ trùng làm mất kết quả khi dùng X07. Chỉ nên gộp lúc trình bày.
- **X21 trên X18b.** Trộn vector lân cận với (a, σ) = (0,5, 2 giây), (0,5, 5 giây), (1, 15 giây) lần lượt cho 45, 48, 49/52 bản tin trong top 10, nhưng trên câu thật chỉ 13, 12, 11/15 so với 13/15 ban đầu. Chưa trộn sẵn vào vector. Ưu tiên xét ngữ cảnh khi truy vấn như X07.
- Chạy lại từ `data_aic/experiments/x18_keyframes/` lần lượt bằng `bash finish.sh`, `bash job.sh score.py score_isolate --isolate`, `bash job.sh score.py score_union --union`, `bash job.sh check_results.py check_results`. Kết quả ở `score*.log`, `ranks*.json`, `check_results.log`. Không dùng `score_dry.log` vì thiếu video. Đã đối chiếu chỉ số frame, chuẩn vector, hạng video X02 và hai lượt chấm. Các phép thử tách riêng từng nhóm, ảnh đại diện và gộp hai kho là thăm dò.

### X21: trộn thông tin frame trước/sau vào vector đã nhúng (24/12, thử trên chỉ mục cũ)

`x18_keyframes/context.py`, chỉ CPU. Vector mới = vector frame + a × trung bình các frame lân cận (trọng số Gauss, độ rộng σ giây).

| MRR theo cảnh | Câu ngắn | Câu dài | Câu Anh ngắn | 15 câu thật |
|---|---|---|---|---|
| Từng frame riêng (hiện nay) | 0,245 | 0,335 | 0,270 | 0,684 |
| a=0,5, σ=2 giây | 0,279 | 0,329 | 0,306 | 0,607 |
| a=1, σ=5 giây | 0,289 | 0,322 | 0,327 | 0,539 |

- Câu ngắn tăng, câu dài không đổi, 15 câu thật tụt với mọi mức trộn Gauss. **Chưa dùng.** Kết quả trên frame dày ở X18b phía trên.

### X05: kho gấp 4,6 lần (22/12)

193.326 keyframe, 873 video. Số thô: `data_aic/experiments/x05_bigger_index/score.log`.

| Bộ | Frame R@10 | Video R@1 |
|---|---|---|
| 206 câu tiếng Anh | 0,956 → 0,927 | 0,864 → 0,850 |
| 206 câu tiếng Việt | 0,898 → 0,864 | 0,777 → 0,714 |
| X02 câu dài (chưa soát) | 0,458 → 0,450 | 0,558 → 0,542 |
| 15 câu thật | 0,867 → 0,867 | 0,667 → 0,667 |

- Tiếng Việt giảm 3,4 điểm, lố ngưỡng "giữ" 0,4 điểm nhưng còn xa ngưỡng "bỏ". Kết luận: chất lượng chịu được kho lớn, chưa cần đổi kiến trúc.
- 7 đích p3 chỉ có trong kho lớn: 4 câu có đúng video trong top 5, hạng 1, 2, 3, 5, 16, 22, 155.
- Tính lại thống kê z-score trên kho mới gần như không đổi gì, nên thêm video không cần index lại từ đầu.
- Chưa đo: tốc độ của Milvus FLAT ở cỡ này.

## Nhóm C: mở rộng

- **"Thử thách tìm lại"** (0 VRAM thêm): xem clip 15 giây, clip biến mất, tả lại để tìm, có tính giờ. Khách hiểu sản phẩm ngay, và mỗi lượt cho một câu test do người viết. Phải xin đồng ý trước khi lưu câu. Có thể làm sau nhóm A, không cần chờ thí nghiệm.
- **"Mục lục bản tin":** chọn ngày, xem danh sách tin có tiêu đề, bấm là phát. X03 đã có dữ liệu. 1.470/1.484 mục đã có dấu trong `data_aic/text/headlines.json`. Còn phải bỏ bảng tên người, và gộp tiêu đề lặp (phần điểm tin đầu giờ trùng với tin chính).
- **Thẻ trích dẫn:** hiện tiêu đề tin và 1–2 câu lời dẫn cạnh kết quả. Chờ X16.

## Quyết định và hướng đã bỏ

- **Chưa bật tự tách câu nhiều cảnh.** Skeptic đặt điều kiện trước khi xem kết quả: ít nhất 3/15 câu thật phải tăng hạng video. Kết quả là 2 thắng, 0 thua, 13 hòa (MRR 0,755 → 0,769). Không gây hại nhưng chưa chứng minh có ích, chuyển thành X07.
- **Bỏ tách câu rồi lấy điểm cao nhất.** Video R@1 trên 15 câu thật tụt từ 10 xuống 6, dù bộ tổng hợp tăng 15–20 điểm. Đây là lý do không dùng riêng bộ tổng hợp để quyết định.
- **Bỏ nút "rồi sau đó…" gọi thẳng TRAKE.** 14 và 22 câu rơi khỏi top 10, thay bằng X08.
- **Không mở 873 video ra công khai.** Chỉ thêm 7/34 đích p3. X05 cho thấy chất lượng chịu được, nhưng không có file video trên máy để phát.
- **Không rerank bằng Qwen3-VL-Reranker-2B.** Số của chính hãng cho thấy truy hồi giảm nhẹ (74,8 → 74,0).
- **Không dịch bằng Qwen3.5-9B.** nDCG 0,609 so với 0,599, tốn thêm 5,6 GB VRAM.
- **Không hiện "độ tin cậy %".** Trung vị điểm hạng 1 gần như nhau khi đích có trong index (5,21) và không có (5,15).
- **Không cho tải video lên, chưa mở API/MCP công khai.**

## Chờ chủ project quyết

- Có chuyển trình phát sang YouTube nhúng không? Chi tiết và các ghi chú không công khai: `data_aic/experiments/private_notes.md` (chỉ có trên máy).
