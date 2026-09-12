#!/bin/sh
set -eu

GROUP=${1:-}
GPU_ID=${2:-4}
MODE=${3:-}

# Backward-compatible dry run: `sh run_backfill_server.sh L23_a --dry-run`.
if [ "$GPU_ID" = "--dry-run" ]; then
  GPU_ID=4
  MODE=--dry-run
fi

case "$GROUP" in
  L23_a|L24_a)
    INTERVAL_SECONDS=1.25
    ;;
  L25_a)
    INTERVAL_SECONDS=2.50
    ;;
  *)
    echo "Usage: sh run_backfill_server.sh {L23_a|L24_a|L25_a} [GPU_ID] [--dry-run]"
    exit 1
    ;;
esac

case "$GPU_ID" in
  ''|*[!0-9]*)
    echo "GPU_ID must be a non-negative integer (got: $GPU_ID)"
    exit 1
    ;;
esac

if [ -n "$MODE" ] && [ "$MODE" != "--dry-run" ]; then
  echo "Unknown option: $MODE"
  echo "Usage: sh run_backfill_server.sh {L23_a|L24_a|L25_a} [GPU_ID] [--dry-run]"
  exit 1
fi

ROOT=/data/home/xdep/jupyterhub/users/tanpn/notebook/AIC2026
PYTHON=/xserver/xapps/conda-envs/tanpn-py310-paddle/bin/python
CACHE=/data/home/xdep/jupyterhub/users/data/cache
OCR_DETECTOR_MODEL=PP-OCRv6_medium_det
OCR_DETECTOR_DIR="$CACHE/paddlex/official_models/$OCR_DETECTOR_MODEL"
OCR_VLLM_SERVER_URL=${OCR_VLLM_SERVER_URL:-http://127.0.0.1:62401/v1}
OCR_VLLM_MODEL=${OCR_VLLM_MODEL:-paddleocr_vl_1.6_fullft}
OCR_VLLM_API_KEY=${OCR_VLLM_API_KEY:-EMPTY}
OCR_VLLM_CONCURRENCY=${OCR_VLLM_CONCURRENCY:-16}
OCR_VLLM_TIMEOUT_SECONDS=${OCR_VLLM_TIMEOUT_SECONDS:-300}

VIDEO_DIR="$ROOT/data/data_AIC2026/Videos_$GROUP"
METADATA_DIR="$ROOT/data/output/$GROUP/keyframes_siglip"
PARQUET_DIR="$ROOT/data/output/$GROUP/parquet_v2"
LOG_DIR="$ROOT/aic2026/debug_log"

export HTTP_PROXY=http://10.30.22.22:8080
export HTTPS_PROXY=http://10.30.22.22:8080
export http_proxy="$HTTP_PROXY"
export https_proxy="$HTTPS_PROXY"
export NO_PROXY="127.0.0.1,localhost,${NO_PROXY:-}"
export no_proxy="$NO_PROXY"
export HF_HOME="$CACHE"
export HF_HUB_CACHE="$CACHE"
export TRANSFORMERS_CACHE="$CACHE"
export SENTENCE_TRANSFORMERS_HOME="$CACHE"
export PADDLE_PDX_CACHE_HOME="$CACHE/paddlex"
export PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True
export CUDA_VISIBLE_DEVICES="$GPU_ID"

test -x "$PYTHON" || { echo "Python environment not found: $PYTHON"; exit 1; }
test -d "$VIDEO_DIR" || { echo "Video directory not found: $VIDEO_DIR"; exit 1; }
test -d "$METADATA_DIR" || { echo "shots JSON directory not found: $METADATA_DIR"; exit 1; }

mkdir -p "$PARQUET_DIR" "$LOG_DIR"
cd "$ROOT/aic2026"

if [ "$MODE" = "--dry-run" ]; then
  "$PYTHON" -u backend/scripts/backfill_keyframes.py \
    --group "$GROUP" \
    --video_dir "$VIDEO_DIR" \
    --metadata_dir "$METADATA_DIR" \
    --parquet_dir "$PARQUET_DIR" \
    --interval_seconds "$INTERVAL_SECONDS" \
    --hf_cache_dir "$CACHE" \
    --cuda_visible_devices "$GPU_ID" \
    --dry_run
  exit 0
fi

test -d "$OCR_DETECTOR_DIR" || {
  echo "OCR detector not found: $OCR_DETECTOR_DIR"
  exit 1
}
"$PYTHON" -c "import cv2, decord, pandas, pyarrow, qwen_vl_utils, requests, paddle, paddleocr, paddlex" || {
  echo "The server Python environment is missing a required dependency"
  exit 1
}
"$PYTHON" -c 'import sys, requests; base=sys.argv[1].rstrip("/"); wanted=sys.argv[2]; key=sys.argv[3]; session=requests.Session(); session.trust_env=False; session.headers.update({"Authorization": f"Bearer {key}"} if key else {}); response=session.get(base + "/models", timeout=30); response.raise_for_status(); models={item["id"] for item in response.json().get("data", [])}; assert wanted in models, f"model {wanted!r} not found; available={sorted(models)}"' "$OCR_VLLM_SERVER_URL" "$OCR_VLLM_MODEL" "$OCR_VLLM_API_KEY" || {
  echo "PaddleOCR-VL vLLM is unavailable: $OCR_VLLM_SERVER_URL (model: $OCR_VLLM_MODEL)"
  echo "Start the vLLM server first, then run this script again."
  exit 1
}

RUN_ID=$(date +%Y%m%d_%H%M%S)
LOG_FILE="$LOG_DIR/backfill_${GROUP}_${RUN_ID}.log"
PID_FILE="$LOG_DIR/backfill_${GROUP}_${RUN_ID}.pid"

nohup "$PYTHON" -u backend/scripts/backfill_keyframes.py \
  --group "$GROUP" \
  --video_dir "$VIDEO_DIR" \
  --metadata_dir "$METADATA_DIR" \
  --parquet_dir "$PARQUET_DIR" \
  --interval_seconds "$INTERVAL_SECONDS" \
  --siglip_model google/siglip2-so400m-patch14-384 \
  --siglip_batch_size 256 \
  --qwen_embedding_model Qwen/Qwen3-VL-Embedding-2B \
  --qwen_image_max_side 768 \
  --qwen_batch_size 64 \
  --decode_batch_size 128 \
  --hf_cache_dir "$CACHE" \
  --cuda_visible_devices "$GPU_ID" \
  --embedding_device cuda:0 \
  --ocr_mode detector_crops \
  --ocr_vllm_server_url "$OCR_VLLM_SERVER_URL" \
  --ocr_vllm_model "$OCR_VLLM_MODEL" \
  --ocr_vllm_api_key "$OCR_VLLM_API_KEY" \
  --ocr_vllm_timeout_seconds "$OCR_VLLM_TIMEOUT_SECONDS" \
  --ocr_vllm_max_retries 3 \
  --ocr_vllm_retry_backoff_seconds 1 \
  --ocr_detector_model "$OCR_DETECTOR_MODEL" \
  --ocr_detector_model_dir "$OCR_DETECTOR_DIR" \
  --ocr_detector_device gpu:0 \
  --ocr_detector_batch_size 16 \
  --ocr_detector_cpu_threads 10 \
  --ocr_detector_limit_side_len 1920 \
  --ocr_detector_pixel_threshold 0.25 \
  --ocr_detector_box_threshold 0.45 \
  --ocr_detector_unclip_ratio 1.7 \
  --ocr_crop_padding_ratio 0.10 \
  --ocr_min_crop_height 48 \
  --ocr_image_max_side 1280 \
  --ocr_max_new_tokens 128 \
  --ocr_batch_size "$OCR_VLLM_CONCURRENCY" \
  --ocr_frame_batch_size 16 \
  --ocr_overlay_cache \
  --ocr_overlay_hash_distance 2 \
  --ocr_overlay_min_iou 0.90 \
  --ocr_prompt 'OCR:' \
  > "$LOG_FILE" 2>&1 &

echo $! > "$PID_FILE"

echo "Started $GROUP backfill at ${INTERVAL_SECONDS}s"
echo "Physical GPU: $GPU_ID (logical device: cuda:0 / gpu:0)"
echo "OCR recognizer: $OCR_VLLM_MODEL at $OCR_VLLM_SERVER_URL"
echo "OCR vLLM concurrency: $OCR_VLLM_CONCURRENCY"
echo "PID: $(cat "$PID_FILE")"
echo "Log: $LOG_FILE"
echo "Output: $PARQUET_DIR"
