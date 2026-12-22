# Plan: cải tiến demo truy vấn video

Cập nhật: 22/12/2026. File này là nguồn chính cho mọi agent làm tiếp. Đối chiếu với `git log` trước khi tin.

## Mục tiêu

Người dùng tìm ra khoảnh khắc mình cần nhanh hơn, và khách vào demo hiểu ngay nó làm được gì. Demo giữ nhẹ, chạy trên một GPU 16 GB dùng chung. Không đưa lại trang nộp bài DRES.

## Đang làm

- **Đã lên demo thật (22/12):** A2 (gõ không dấu) và tìm theo tiêu đề tin. Commit `9a681fc`, `32228a1`, đã đẩy lên nhánh `minh`, chưa gộp vào `main`. Quay về bản cũ: tag lại image `aic2026-{backend,frontend}:before-limits` (trước khi có giới hạn) hoặc `:before-headlines` thành `latest` rồi `docker compose up -d --no-build`.
- **Bước kế tiếp:** chấm lại X07 khi có `reviewed.json`; song song làm A3, A5 (phút đầu tiên, kết quả dễ đọc) và A6 (câu trên 500 ký tự).
- **Chờ người soát 120 câu của X02:** mở `data_aic/experiments/x02_testset/review.html`, soát 60 clip đầu trước, bấm "Tải file kết quả", chép `reviewed.json` vào cùng thư mục. Sau đó chấm lại X07.
- Có project khác dùng chung GPU: xem `nvidia-smi` trước mỗi job.

## Tiến độ

| Việc | Trạng thái |
|---|---|
| Tranh luận 3 agent, 2 vòng | Xong 22/12 |
| Nhóm A: sửa demo, không cần GPU | A1, A2, A8 đã lên demo |
| Nhóm B: thí nghiệm | X01, X03, X04 đạt. X05 gần đạt. X02 xong bản nháp, chờ soát |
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
- [ ] **A3. Phút đầu tiên.** 5–6 câu mẫu có kết quả tính sẵn, một câu giới thiệu kho video, báo "đang đánh thức model", hiện bản dịch.
- [ ] **A4. Không mất chỗ.** Truy vấn nằm trong URL, bấm Back vẫn còn kết quả, form thu gọn trên điện thoại.
- [ ] **A5. Kết quả dễ đọc.** Tiêu đề và ngày phát từ `media-info` thay cho mã video, gộp frame cùng cảnh (trong 10 giây), thanh thời gian các chỗ khớp trong mỗi video, bỏ điểm thô, ẩn ô OCR/ASR khi chưa có dữ liệu.
- [ ] **A6. Nhận câu trên 500 ký tự.** Có 4 câu thi thật đang bị từ chối.
- [x] **A8. Chặn tràn RAM khi model ngủ rồi thức** (lên demo 20:35 ngày 22/12, RAM sau lần ngủ đầu 3,5 GB). Thêm `MALLOC_MMAP_THRESHOLD_: "1048576"` vào `environment` của backend trong `docker-compose.yml`. Lý do ở kết quả X04.
- [ ] **A7. Trang benchmark** thêm khoảng tin cậy và tách theo nhóm video.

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
| X02 (nháp xong) | Có bộ test ít thiên lệch hơn | 120 clip ở thời điểm ngẫu nhiên, không lấy từ keyframe trong index, chia đều L21/L22/L24, bỏ clip mờ trước khi tả. Qwen3.5-9B tả, người sửa. Khóa một nửa làm tập test | Xếp hạng các phương pháp cũ cùng chiều với 15 câu thật / ngược chiều | 6,6 GB (README) |
| X03 ✅ | Tiêu đề tin và chữ trong cảnh cứu câu có tên riêng | OCR 5 bản tin, loại dòng chữ chạy, tìm bằng BM25 có dấu và không dấu; 30 câu có tên riêng. Code cũ ở commit `124fca1` | Cứu ≥ 5 câu và không hại câu thường / không đạt | 2–7 GB |
| X04 ✅ | Giữ trọng số trong RAM giảm thời gian chờ | Chuyển model giữa CPU và GPU thay vì nạp lại từ đĩa, đo 10 lần | < 4 giây / vượt trần RAM 8 GB | 4,6 GB |
| X05 (gần đạt) | Kho gấp 4,6 lần vẫn tìm tốt | Nhúng 151.668 keyframe còn lại trên đĩa, chỉ dùng nội bộ; đo bộ tổng hợp và 7 đích p3 | R@10 giảm ≤ 3 điểm / > 8 điểm. **Kết quả: −2,9 (Anh), −3,4 (Việt)** | ~4 GB, ~90 phút |
| X06 | **Táo bạo:** SigLIP2 hiểu thẳng tiếng Việt, bỏ được bước dịch | LoRA cho text encoder: kéo vector câu Việt có và không dấu về vector câu Anh tương ứng. Cần chọn kho câu song ngữ có giấy phép phù hợp | Không dấu R@10 ≥ 0,80, có dấu không giảm / không đạt | 8–10 GB |

### Chờ X02 (cần bộ test đáng tin)

| # | Giả thuyết | Cách làm | Giữ / bỏ | GPU |
|---|---|---|---|---|
| X07 | Tách câu + cửa sổ ±30 giây giúp câu nhiều cảnh | Trung bình điểm cả câu và điểm từng câu con; bỏ qua câu đơn. Từ `rt/cpu15.py` | MRR video tăng, khoảng tin cậy trên 0 / không | Không |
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

**X02, 22/12: xong bản nháp, đạt điều kiện sơ bộ.** 120 clip từ 100 video, 40 clip mỗi nhóm L21/L22/L24. Mỗi clip có câu ngắn, câu dài và câu tiếng Anh do Qwen3.5-9B viết, **chưa ai soát**. Có lúc model lẫn chữ Hán hoặc đoán nguyên nhân; 8 câu ngắn chỉ tả MC.

| Câu dài (trung vị 43 từ) | Video R@1 | Frame R@10 | Trên 15 câu thật, video R@1 |
|---|---|---|---|
| Không dịch | 0,233 | 0,258 | 0,400 |
| Tách câu, lấy điểm cao nhất | 0,392 | 0,425 | 0,400 |
| Hiện nay | 0,558 | 0,458 | 0,667 |
| Cả câu + cửa sổ 30 giây (X07) | 0,633 | 0,533 | 0,667 |

- Bộ mới cho cùng thứ tự với 15 câu thật, kể cả chỗ bộ cũ sai: bộ cũ bảo "tách câu lấy max" thắng, bộ này và câu thật đều bảo nó thua. Riêng "chỉ SigLIP2" so với hiện nay thì hai bộ lệch nhau một câu trên 15 câu thật, nằm trong nhiễu.
- Khó hơn bộ cũ nhiều: frame R@10 câu ngắn 0,392 (bộ cũ 0,898), nên còn chỗ để đo. L24 (lân sư rồng) rất thấp: 0,075, vì các clip gần như giống nhau.
- **X07, xem trước trên câu nháp:** video MRR 0,664 → 0,718, khoảng tin cậy [-0,000; +0,110], tức vừa chạm chứ chưa qua ngưỡng. Lợi nằm ở tin tức (L21+L22: +0,085 [+0,020; +0,157]), L24 không lợi. Kết luận sau khi có câu đã soát.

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
- X02 cần người soát 120 câu mô tả, ít nhất 60 câu đầu.
