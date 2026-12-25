# AIC2026 · Video Retrieval

[![Live demo](https://img.shields.io/badge/demo-aic.nvming.id.vn-4f46e5)](https://aic.nvming.id.vn)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue)](LICENSE)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.8-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Next.js](https://img.shields.io/badge/Next.js-16-000000?logo=nextdotjs&logoColor=white)
![Milvus](https://img.shields.io/badge/Milvus-2.5-00A1EA?logo=milvus&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-compose-2496ED?logo=docker&logoColor=white)

Find moments in a news video collection by describing them, in English or Vietnamese, or with an example image.
Built by **Team Peakleball** (AIC2026-205) for the Ho Chi Minh City AI Challenge 2026.

**Live demo:** https://aic.nvming.id.vn (it runs on a home machine, so it is sometimes offline)

![Demo: a Vietnamese prompt, the matching frames, the video at that moment, the benchmark page](docs/demo.gif)

## Features

- **Text search:** describe a scene and get the closest keyframes, grouped by video. Vietnamese prompts are translated to English before they are encoded, and accents are put back first when they were typed without them.
- **News headlines:** a prompt that mentions a story ("đánh bạc xóc đĩa ở Gia Lai") also finds it by the headline shown on screen, and results carry the title of their story.
- **Lecture slides:** a prompt about a lesson finds the slide by the text written on it, and the video plays from the moment that slide appears.
- **Image search:** upload or paste an image, or find frames similar to a result.
- **TRAKE:** describe a sequence of events and get the video and the keyframe for each one, in order.
- **Video player:** opens at the exact frame and steps through it frame by frame.
- **Links:** a search lives in the page address, so it can be shared, and going back returns to the same results.
- **CSV export:** collect frames into a submission file.
- **Benchmark page** (`/benchmark`): every measurement below, recomputed by one script.

## Architecture

```mermaid
flowchart LR
    subgraph offline["Offline: build the index once"]
        V[Videos] --> K["Keyframe extraction<br/>shot detection + SigLIP2 dedup"]
        K --> E1[SigLIP2 image embeddings]
        K --> E2[PE-Core image embeddings]
        E1 & E2 --> F["Center and concatenate<br/>2176-d vector per keyframe"]
    end

    F --> M[("Milvus<br/>FLAT, inner product")]

    subgraph online["Online: per request"]
        U[Browser] -->|cloudflared| FE["Next.js frontend :3000"]
        FE -->|/api proxy| BE["FastAPI backend :8000"]
        BE --> T["Restore accents, envit5 vi→en<br/>(Vietnamese only)"]
        T --> Q["SigLIP2 + PE-Core text encoders<br/>z-scored, weighted 0.6 / 0.4"]
        Q -->|one search| M
        M --> R["Top frames, headline match,<br/>optional OCR/ASR RRF, TRAKE alignment"]
        R --> FE
    end
```

Both models' scores are z-scored and mixed with fixed weights. That mixture is written as one inner product, so Milvus stores a single vector per keyframe and runs one search per query (`backend/app/services/fusion.py`). GPU models load on first use and are freed after `MODEL_IDLE_MINUTES` without requests.

### Models and how they are combined

| Stage | Model | Size | How it is used |
|---|---|---|---|
| Image/text encoder | `google/siglip2-so400m-patch14-384` | 1.1 B, bf16 | 1152-d, z-scored, weight **0.6** |
| Image/text encoder | `timm/PE-Core-L-14-336` | 671 M, fp16 | 1024-d, z-scored, weight **0.4** |
| Query translation | `VietAI/envit5-translation` | 275 M | Vietnamese → English; text embedding = **0.7** translation + **0.3** original |
| Missing accents | `nrl-ai/vn-diacritic-vit5-base` | 220 M | Restores unaccented Vietnamese from 5 words up; shorter prompts get suggestions |
| Headlines | PP-OCRv6 + Qwen3.5-VL (offline) | | BM25 on accent-free syllables; a match adds up to **3** z-score points to the story's keyframes |
| Vector search | Milvus standalone, FLAT index | 41,658 × 2176 | exact inner product, one search per query |
| Text filters (optional) | OCR / ASR text in Milvus | | merged with reciprocal rank fusion (k = 60) |

## Results

Measured on an RTX 5060 Ti 16 GB over 41,658 keyframes from 103 videos (groups L21, L22, L24).

> **About the test set.** There is no public ground truth for this data, so we generated one: 60 queries made of 3–4 ordered events (206 events in all), each described in English and Vietnamese by Qwen3.5-VL from the indexed keyframes. A hit is a keyframe within ±1 s of the described moment. Because the descriptions come from the indexed frames, absolute scores are higher than in real use. Use them to compare methods with each other.

**Text → frame retrieval** (206 events)

| Query | Setup | R@1 | R@5 | R@10 | nDCG@10 | MRR |
|---|---|---|---|---|---|---|
| English | SigLIP2 only | 0.553 | 0.830 | 0.903 | 0.661 | 0.668 |
| English | SigLIP2 + PE-Core | **0.665** | **0.913** | **0.956** | **0.747** | **0.770** |
| Vietnamese | SigLIP2 only, no translation | 0.359 | 0.660 | 0.733 | 0.501 | 0.490 |
| Vietnamese | + translation | 0.466 | 0.767 | 0.854 | 0.600 | 0.601 |
| Vietnamese | + translation + PE-Core | **0.573** | **0.845** | **0.898** | **0.669** | **0.682** |

**Choosing the second model** (nDCG@10; "held-out" sets the fusion weight on half the queries and scores the other half)

| Setup | English | Vietnamese (translated) | Held-out EN | Images/s | VRAM |
|---|---|---|---|---|---|
| SigLIP2 only | 0.661 | 0.600 | 0.611 | 44 | 3.3 GB |
| + MetaCLIP 2 H/14 (z-score) | 0.684 | 0.636 | 0.639 | 39 | 4.9 GB |
| + PE-Core L/14, RRF | 0.701 | 0.639 | 0.654 | 76 | 2.5 GB |
| **+ PE-Core L/14, z-score (used)** | **0.746** | 0.669 | **0.717** | 76 | 2.5 GB |
| + PE-Core + MetaCLIP 2 | 0.744 | **0.673** | 0.710 | | 7.4 GB |

**Translating Vietnamese prompts** (SigLIP2 only)

| Translator | R@1 | nDCG@10 | Latency | VRAM |
|---|---|---|---|---|
| None | 0.354 | 0.498 | | |
| Helsinki-NLP opus-mt-vi-en (75 M) | 0.413 | 0.516 | 36 ms | 0.37 GB |
| envit5-translation (275 M) | 0.447 | 0.569 | 107 ms | 1.0 GB |
| **envit5, 0.7 translation + 0.3 original (used)** | 0.466 | 0.599 | 107 ms | 1.0 GB |
| Qwen3.5-9B via Ollama | **0.500** | **0.609** | 361 ms | 6.6 GB |

**Vietnamese typed without accents** (206 events)

| Query | R@1 | R@10 | MRR |
|---|---|---|---|
| With accents | 0.573 | 0.898 | 0.682 |
| Without accents, searched as typed | 0.102 | 0.223 | 0.147 |
| **Without accents, restored (used)** | 0.451 | 0.825 | 0.581 |

**TRAKE: ordered events in one video** (mean of R@1, 5, 20, 50, 100)

| Variant | English | Vietnamese |
|---|---|---|
| DANTE as in the paper | 0.726 | 0.559 |
| + per-event score normalization, λ = 0.01/s | 0.732 | 0.609 |
| + alternative keyframes around each event | 0.841 | 0.710 |
| + Vietnamese translation | 0.841 | 0.773 |
| **+ PE-Core (used)** | **0.899** | **0.849** |

**Speed and memory**

| Measurement | Value |
|---|---|
| Text search, end to end (English) | 19 ms p50 |
| Text search, end to end (Vietnamese, with translation) | 139 ms p50 |
| Image query encoding | 40 ms p50 |
| TRAKE search | 56 ms p50 |
| Milvus FLAT search, top 100 | 9 ms p50 (HNSW ef=200 was 1.6 ms, but only 0.980 recall@100) |
| VRAM with all models loaded / after idle unload | 4.6 GB / 0.02 GB, first request after unload waits 8 s |
| Frame decoding, PyAV vs decord | 7.5 vs 29 ms per frame, identical pixels |

Reproduce with `python -m backend.scripts.run_benchmark`; the report goes to `data_aic/benchmarks/report.json` and is shown at `/benchmark`.

## Quick start (Docker)

Needs an NVIDIA GPU (about 5 GB VRAM), Docker and the NVIDIA Container Toolkit. The index is built on the host (next section); the containers only serve it, and data and model weights are mounted, not copied into images.

```bash
cp .env.example .env              # set DATA_DIR and HF_CACHE
bash demo.sh on                   # starts Milvus if needed, then backend (GPU) + frontend
bash demo.sh status               # containers, models loaded or sleeping, idle time, GPU memory
bash demo.sh off                  # stops backend + frontend (Milvus keeps running)
```

`demo.sh` also has `restart`, `rebuild` (after code changes) and `logs [service]`. The UI is on `http://localhost:3000` and is the only service meant to be public: point a tunnel at it, for example `cloudflared tunnel --url http://localhost:3000`. The API stays on `127.0.0.1:8000`, and the backend container is capped at 8 GB RAM.

Settings in `.env`:

| Variable | Default | Meaning |
|---|---|---|
| `DATA_DIR` | `./data_aic` | videos, keyframes, embeddings |
| `HF_CACHE` | `~/.cache/huggingface` | model weights (the container runs offline) |
| `VIDEO_GROUPS` | `L21,L22,L24,L25` | video groups to index and serve |
| `MODEL_IDLE_MINUTES` | `15` | free GPU models after this many idle minutes, `0` keeps them loaded |
| `FRONTEND_BIND` / `FRONTEND_PORT` | `127.0.0.1` / `3000` | where the UI listens |

Change a value, then run `bash demo.sh on` again; `restart` does not reread `.env`.

## Build the index

Run from the repository root with the backend requirements installed.

```bash
./vectordb/launch.sh start                                   # Milvus
pip install -r backend/requirements.txt
python backend/scripts/convert_faststart.py --dir data_aic   # faster seeking in browsers
python -m backend.scripts.embed_keyframes                    # SigLIP2
python -m backend.scripts.embed_keyframes --model pe_core
python -m backend.scripts.index_milvus --recreate            # also saves the fusion statistics
```

Re-run `index_milvus` after adding keyframes, then restart the API. Expected data layout:

```
data_aic/
  Videos_L21_a/video/L21_V001.mp4
  keyframes/L21_V001/L21_V001_frame_000420.jpg
  embeddings/siglip2/L21_V001.npz
  embeddings/pe_core/L21_V001.npz
  embeddings/fusion_stats.npz
  text/headlines.json          # optional on-screen headlines, see below
  text/slides.json             # optional lecture slides, see below
  text/L21_V001.jsonl          # optional OCR/ASR, see below
```

<details>
<summary>Download the models into the mounted cache</summary>

```bash
export HF_HOME=/mnt/data/Application/hf_cache
python -c "import open_clip; open_clip.create_model_and_transforms('hf-hub:timm/PE-Core-L-14-336')"
python -c "from huggingface_hub import snapshot_download; snapshot_download('VietAI/envit5-translation')"
python -c "from huggingface_hub import snapshot_download; snapshot_download('nrl-ai/vn-diacritic-vit5-base')"
```
</details>

<details>
<summary>On-screen headlines (optional)</summary>

Needs PaddleOCR, and Ollama with a vision model for titles with correct accents. The bar's position is set for the "60 Giây" bulletins (L21, L22).

```bash
pip install -r backend/requirements-extract.txt
python -m backend.scripts.build_headlines                    # writes data_aic/text/headlines.json
```

Restart the API to load the file; Milvus does not need re-indexing.
</details>

<details>
<summary>Lecture slides (optional)</summary>

Needs PaddleOCR. Run it before `embed_keyframes`, which then keeps one keyframe per slide for these videos (L25).

```bash
pip install -r backend/requirements-extract.txt
python -m backend.scripts.build_slides                       # writes data_aic/text/slides.json
```
</details>

<details>
<summary>OCR / ASR filters (optional)</summary>

Put one `data_aic/text/<video_id>.jsonl` per video, one line per keyframe, then re-run `index_milvus --recreate`:

```json
{"frame_idx": 420, "ocr_text": "text on screen", "asr_text": "spoken words"}
```
</details>

<details>
<summary>Run without Docker</summary>

```bash
uvicorn backend.app.main:app --port 8000                     # API
cd frontend && npm install && npm run dev                    # UI on :3000, proxies /api
```

Other backend settings are in `backend/.env.example`.
</details>

## Project structure

```
backend/
  app/
    api/            search, media (frames, video stream), trake, benchmarks
    services/       SigLIP2 and PE-Core encoders, fusion, translation, retrieval, TRAKE, idle unloading
    db/             Milvus access
    core/           settings, video library, frame decoding
  scripts/          keyframe extraction, embedding, indexing, benchmarks
  tests/
frontend/
  app/              pages: search, trake, create-csv, benchmark
  components/ hooks/ lib/ types/
vectordb/           Milvus standalone (docker compose + launch.sh)
report/             technical report (LaTeX)
docker-compose.yml  backend + frontend
demo.sh             start, stop and inspect the demo
```

## Tests

```bash
python -m unittest discover -s backend/tests -t .
```

## License

Apache 2.0, see [LICENSE](LICENSE).
