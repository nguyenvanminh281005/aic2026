from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from loguru import logger
from pymilvus.exceptions import MilvusException

from backend.app.api import benchmarks, media, search, trake
from backend.app.core.config import settings
from backend.app.core.library import library
from backend.app.core.request_log import RequestLogMiddleware
from backend.app.core.traffic import TrafficLimitMiddleware
from backend.app.db.vector_store import vector_store
from backend.app.services.embedding import embedder
from backend.app.services.examples import examples
from backend.app.services.headlines import headline_index
from backend.app.services.pe_core import pe_embedder
from backend.app.services.lazy_model import IdleUnloader, model_details, model_status
from backend.app.services.sentence_context import context_index
from backend.app.services.slides import slide_index


@asynccontextmanager
async def lifespan(_app: FastAPI):
    embedder.load()
    pe_embedder.load()
    unloader = IdleUnloader(settings.MODEL_IDLE_MINUTES * 60)
    unloader.start()
    try:
        indexed = vector_store.count()
        logger.info(f"{indexed} keyframes indexed, {len(library.videos)} videos on disk")
    except Exception as exc:
        indexed = None
        logger.error(f"Vector store is not ready: {exc}")
    if context_index is not None:
        context_index.load()  # stops the start-up if the embeddings are missing, instead of failing on every search
        if indexed not in (None, context_index.count):
            logger.warning(f"Sentence context has {context_index.count} keyframes, Milvus {indexed}; index again")
    examples.prepare(search.answer_text)
    yield
    unloader.stop()


app = FastAPI(title="Video Retrieval API", version="2.0.0", lifespan=lifespan)

# The last one added is outermost: log, then CORS, then limits, so refusals are logged and readable.
app.add_middleware(TrafficLimitMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_methods=["GET", "HEAD", "POST"],
    allow_headers=["*"],
    expose_headers=["Content-Range", "Accept-Ranges", "Content-Length", "X-Request-Id"],
)
app.add_middleware(RequestLogMiddleware)


@app.exception_handler(MilvusException)
async def milvus_unavailable(_request: Request, exc: MilvusException):
    logger.error(f"Milvus error: {exc}")
    return JSONResponse({"detail": "Vector database is unavailable"}, status_code=503)


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "keyframes": vector_store.count(),
        "models": [settings.SIGLIP_MODEL, settings.PE_MODEL],
        "models_loaded": model_status(),
        "idle": {"unload_after_minutes": settings.MODEL_IDLE_MINUTES, "models": model_details()},
        "text_filters": {name: vector_store.has_text(f"{name}_text") for name in ("ocr", "asr")},
        "headlines": len(headline_index.headlines),
        "slides": len(slide_index.slides),
        "sentence_context": context_index is not None,
    }


for module in (search, media, trake, benchmarks):
    app.include_router(module.router, prefix="/api")
