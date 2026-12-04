from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from loguru import logger
from pymilvus.exceptions import MilvusException

from backend.app.api import benchmarks, media, search, trake
from backend.app.core.config import settings
from backend.app.core.library import library
from backend.app.db.vector_store import vector_store
from backend.app.services.embedding import embedder


@asynccontextmanager
async def lifespan(_app: FastAPI):
    embedder.load()
    try:
        logger.info(f"{vector_store.count()} keyframes indexed, {len(library.videos)} videos on disk")
    except Exception as exc:
        logger.error(f"Vector store is not ready: {exc}")
    yield


app = FastAPI(title="Video Retrieval API", version="2.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_methods=["GET", "HEAD", "POST"],
    allow_headers=["*"],
    expose_headers=["Content-Range", "Accept-Ranges", "Content-Length"],
)


@app.exception_handler(MilvusException)
async def milvus_unavailable(_request: Request, exc: MilvusException):
    logger.error(f"Milvus error: {exc}")
    return JSONResponse({"detail": "Vector database is unavailable"}, status_code=503)


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "keyframes": vector_store.count(),
        "model": settings.SIGLIP_MODEL,
        "text_filters": {name: vector_store.has_text(f"{name}_text") for name in ("ocr", "asr")},
    }


for module in (search, media, trake, benchmarks):
    app.include_router(module.router, prefix="/api")
