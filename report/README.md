# Báo cáo kỹ thuật Peakleball — AI Challenge TP.HCM 2026

- `main.tex`: nguồn LaTeX tiếng Việt, bố cục dự kiến 4 trang A4.
- `main.pdf`: bản biên dịch để xem trước.
- `assets/`: nơi đặt screenshots khi được cung cấp.
- `build.sh`: biên dịch bằng XeLaTeX, cần font Noto Serif/Noto Sans.

Đây là bản thảo. Hai khung ảnh giao diện và hai tình huống được để trống theo yêu cầu. Chưa có số liệu đánh giá; không tự tạo kết quả thi.

## Biên dịch

```bash
cd /home/first-ai/project/AIC2026/aic2026/report
bash build.sh
```

## Căn cứ nội dung

Mã nguồn được đối chiếu với `../`, commit `ed49479` (12/9/2026), mới hơn bản trong `../../aic2026_main_latest/` tại commit `451c36c` (20/8/2026). Không pull hoặc chỉnh sửa hệ thống ứng dụng trong quá trình viết báo cáo.

- Keyframe: `backend/scripts/extract_keyframes_siglip.py`.
- Mô hình: `backend/app/services/ai/siglip.py`, `qwen_embedding.py`, `paddle_qwen_ocr.py`.
- Chỉ mục: `backend/app/db/milvus_ops.py`.
- Truy xuất: `backend/app/api/v1/endpoints/search.py`.
- Xuất đáp án: `frontend/app/create-csv/page.tsx`.
- Cấu hình LoRA: `../../model/qwen3.5_9B_r_16_alpha_32_aio/lora_adapter/adapter_config.json`.
- Dataset: https://huggingface.co/datasets/5CD-AI/Viet-Handwriting-flash2 (trang công khai đã đối chiếu; không tải dữ liệu gated).
- Thông tin đội, mô hình thực dùng, frozen vision, GPU, Gemini, cách chia câu và CSV: do người dùng xác nhận.

Tên GPU host được giữ nguyên là “5060, 16 GB VRAM” theo thông tin cung cấp; chưa tự suy ra biến thể Ti. Không coi giá trị mặc định trong mã là cấu hình của các đợt thi. Không đưa ASR, tìm theo đối tượng, RRF hoặc thuật toán TRAKE vào danh sách thành phần đã dùng do chưa được đội xác nhận.

## Bổ sung trước khi nộp

1. Thay hai khung trống ở mục 4 bằng screenshots thực tế và chú thích.
2. Điền mục 5 bằng các tình huống thật/thử nghiệm có ghi rõ nguồn, thao tác và kết quả.
3. Nếu có minh chứng, bổ sung số liệu và so sánh phù hợp; không bắt buộc tự tạo benchmark.
4. Xóa nhãn bản thảo và cập nhật phần phạm vi đánh giá sau khi đã bổ sung; kiểm tra lại tổng số trang.
