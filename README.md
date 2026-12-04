# AIC2026 · Video Retrieval

Search moments in a video collection with a text prompt or an example image.

- **Frontend:** Next.js (`frontend/`)
- **Backend:** FastAPI (`backend/`)
- **Vector database:** Milvus standalone (`vectordb/`)
- **Embedding models:** SigLIP2 `so400m-patch14-384` fused with PE-Core `L14-336`

## Data layout

```
data_aic/
  Videos_L21_a/video/L21_V001.mp4
  keyframes/L21_V001/L21_V001_frame_000420.jpg
  embeddings/siglip2/L21_V001.npz      # created by step 2
  embeddings/pe_core/L21_V001.npz
  embeddings/fusion_stats.npz          # written by index_milvus
```

## Run locally

Commands run from the repository root unless noted.

```bash
# 1. Vector database
./vectordb/launch.sh start

# 2. Build the index (once)
pip install -r backend/requirements.txt
python backend/scripts/convert_faststart.py --dir data_aic   # faster seeking in browsers
python -m backend.scripts.embed_keyframes
python -m backend.scripts.embed_keyframes --model pe_core
python -m backend.scripts.index_milvus --recreate

# 3. API on :8000
uvicorn backend.app.main:app --port 8000

# 4. Web UI on :3000 (proxies /api to the backend)
cd frontend && npm install && npm run dev
```

Which video groups get indexed is set by `VIDEO_GROUPS` (default `L21,L22,L24`).
See `backend/.env.example` for the other settings.

## Run with Docker

Needs the NVIDIA Container Toolkit. The index (step 2 above) is built on the host;
the containers only serve it. Model weights and data are mounted, not copied into images.

```bash
cp .env.example .env              # set DATA_DIR and HF_CACHE
./vectordb/launch.sh start        # Milvus, creates the "milvus" network
docker compose up -d --build      # backend (GPU) + frontend
```

The UI is on `http://localhost:3000` and is the only service meant to be public:
point a tunnel at it, for example `cloudflared tunnel --url http://localhost:3000`.
The API stays bound to `127.0.0.1:8000`. The backend container is capped at 8 GB RAM.

## Two models, one search

Every keyframe is encoded by SigLIP2 and by PE-Core. Their scores are z-scored and
mixed (`SIGLIP_WEIGHT`, default 0.6), which is written as a single inner product, so
Milvus stores one 2176-dimension vector per keyframe and searches once
(`backend/app/services/fusion.py`). `index_milvus` saves the keyframe statistics this
needs; re-run it after adding keyframes, then restart the API (TRAKE caches keyframe vectors). Download PE-Core once into the mounted cache:

```bash
HF_HOME=/mnt/data/Application/hf_cache python -c "import open_clip; open_clip.create_model_and_transforms('hf-hub:timm/PE-Core-L-14-336')"
```

## Vietnamese prompts and idle GPU memory

Prompts containing Vietnamese letters are translated to English (PE-Core only reads English) with
`VietAI/envit5-translation` (about 1 GB VRAM, ~0.1 s) and the two text embeddings are
mixed, which brings Vietnamese search close to English (see `/benchmark`). Download the
model once into the mounted cache, since the container runs offline:

```bash
HF_HOME=/mnt/data/Application/hf_cache python -c "from huggingface_hub import snapshot_download; snapshot_download('VietAI/envit5-translation')"
```

The models are unloaded after `MODEL_IDLE_MINUTES` (default 15) without requests and
loaded again by the next one, which then waits a few seconds. `TRANSLATE_QUERIES=false`
turns translation off; `/api/health` shows which models are loaded.

## OCR / ASR filters (optional)

Put one `data_aic/text/<video_id>.jsonl` per video, one line per keyframe, then re-run
`index_milvus --recreate`:

```json
{"frame_idx": 420, "ocr_text": "text on screen", "asr_text": "spoken words"}
```

## Tests

```bash
python -m unittest discover -s backend/tests -t .
```
