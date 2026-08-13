#!/bin/sh
set -e

ROOT=/data/home/xdep/jupyterhub/users/tanpn/notebook/AIC2026
PYTHON=/xserver/xapps/conda-envs/tanpn-py310-paddle/bin/python

VIDEO_DIR="$ROOT/data/data_AIC2026/Videos_L27_a"
OUTPUT_DIR="$ROOT/data/output/L27_a/keyframes_siglip"
PARQUET_DIR="$ROOT/data/output/L27_a/parquet_files"

CACHE=/data/home/xdep/jupyterhub/users/data/cache
OCR_MODEL=/data/home/xdep/jupyterhub/users/nam/ocr_v2/data/finetune/qwen3.5_9B_r_16_alpha_32_aio/lora_adapter
OCR_DETECTOR_DIR="$CACHE/paddlex/official_models/PP-OCRv6_medium_det"

LOG_DIR="$ROOT/aic2026/debug_log"
RUN_ID=$(date +%Y%m%d_%H%M%S)
LOG_FILE="$LOG_DIR/prepare_L27_${RUN_ID}.log"
PID_FILE="$LOG_DIR/prepare_L27_${RUN_ID}.pid"

export HTTP_PROXY=http://10.30.22.22:8080
export HTTPS_PROXY=http://10.30.22.22:8080
export http_proxy="$HTTP_PROXY"
export https_proxy="$HTTPS_PROXY"

export HF_HOME="$CACHE"
export HF_HUB_CACHE="$CACHE"
export TRANSFORMERS_CACHE="$CACHE"
export SENTENCE_TRANSFORMERS_HOME="$CACHE"
export PADDLE_PDX_CACHE_HOME="$CACHE/paddlex"
export CUDA_VISIBLE_DEVICES=4

test -x "$PYTHON" || { echo "Python environment not found: $PYTHON"; exit 1; }
test -d "$VIDEO_DIR" || { echo "Video directory not found: $VIDEO_DIR"; exit 1; }
test -f "$OCR_MODEL/adapter_config.json" || { echo "OCR adapter not found: $OCR_MODEL"; exit 1; }

"$PYTHON" -c "import decord, pyarrow, qwen_vl_utils; from paddleocr import TextDetection" || {
  echo "Missing Python dependencies. Install with:"
  echo "$PYTHON -m pip install -U decord qwen-vl-utils peft==0.19.1"
  exit 1
}

if ! "$PYTHON" -c 'from packaging.version import Version; import paddleocr, paddlex; ok = Version(paddleocr.__version__) >= Version("3.7.0") and Version(paddlex.__version__) >= Version("3.7.0"); print(f"Current Paddle OCR stack: paddleocr={paddleocr.__version__}, paddlex={paddlex.__version__}"); raise SystemExit(0 if ok else 1)'; then
  echo "Upgrading PaddleOCR/PaddleX for PP-OCRv6 support"
  "$PYTHON" -m pip install -U --upgrade-strategy only-if-needed \
    "paddleocr==3.7.0" \
    "paddlex[ocr-core]>=3.7.0,<3.8.0"
fi

"$PYTHON" -c 'import paddle, paddleocr, paddlex; from paddleocr import TextDetection; print(f"Paddle versions: paddle={paddle.__version__}, paddleocr={paddleocr.__version__}, paddlex={paddlex.__version__}")'

if [ ! -f "$OCR_DETECTOR_DIR/inference.json" ]; then
  echo "Downloading PP-OCRv6 detector to $OCR_DETECTOR_DIR"
  "$PYTHON" -c \
    'import sys; from huggingface_hub import snapshot_download; snapshot_download(repo_id="PaddlePaddle/PP-OCRv6_medium_det", local_dir=sys.argv[1])' \
    "$OCR_DETECTOR_DIR"
fi

mkdir -p "$OUTPUT_DIR" "$PARQUET_DIR" "$LOG_DIR"
cd "$ROOT/aic2026"

nohup "$PYTHON" -u backend/scripts/prepare_data.py \
  --dir "$VIDEO_DIR" \
  --output_dir "$OUTPUT_DIR" \
  --parquet_dir "$PARQUET_DIR" \
  --extractor siglip2 \
  --siglip_model google/siglip2-so400m-patch14-384 \
  --scene_threshold 24 \
  --sample_rate 9.0 \
  --diversity_threshold 0.85 \
  --siglip_batch_size 128 \
  --qwen_embedding_model Qwen/Qwen3-VL-Embedding-2B \
  --qwen_image_max_side 768 \
  --qwen_batch_size 32 \
  --hf_cache_dir "$CACHE" \
  --cuda_visible_devices 4 \
  --embedding_device cuda:0 \
  --ocr_model_dir "$OCR_MODEL" \
  --ocr_detector_model PP-OCRv6_medium_det \
  --ocr_detector_model_dir "$OCR_DETECTOR_DIR" \
  --ocr_detector_device gpu:0 \
  --ocr_detector_batch_size 8 \
  --ocr_detector_cpu_threads 10 \
  --ocr_detector_mkldnn \
  --ocr_detector_limit_side_len 1920 \
  --ocr_detector_pixel_threshold 0.25 \
  --ocr_detector_box_threshold 0.4 \
  --ocr_detector_unclip_ratio 1.7 \
  --ocr_crop_padding_ratio 0.10 \
  --ocr_min_crop_height 48 \
  --ocr_image_max_side 1280 \
  --ocr_max_new_tokens 128 \
  --ocr_batch_size 8 \
  --ocr_overlay_cache \
  --ocr_overlay_hash_distance 2 \
  --ocr_overlay_min_iou 0.90 \
  --ocr_prompt_mode handwriting \
  --ocr_cpu_max_memory_gib 24 \
  > "$LOG_FILE" 2>&1 &

echo $! > "$PID_FILE"

echo "Started L27 pipeline"
echo "PID: $(cat "$PID_FILE")"
echo "Log: $LOG_FILE"
