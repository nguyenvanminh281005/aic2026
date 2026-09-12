from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger
from backend.app.api.v1.endpoints import search, ingest, media, trake
from backend.app.core.config import settings
from backend.app.services.ai.siglip import siglip_service
from backend.app.services.ai.qwen_embedding import qwen_embedding_service
from backend.app.db.milvus_ops import milvus_service

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Preload only the embedding models used by retrieval endpoints.
    siglip_service.load_model()
    qwen_embedding_service.load_model()
    
    # Connect to DB
    try:
        milvus_service.connect()
        milvus_service.create_collection() # Ensure collection exists
    except Exception as e:
        logger.error(f"Milvus initialization failed: {e}")
        
    yield
    # Clean up if necessary
    pass

app = FastAPI(
    title="Video Retrieval API",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Content-Range", "Accept-Ranges", "Content-Length", "Content-Type", "ETag"],
)

@app.get("/")
async def root():
    return {"message": "Welcome to Video Retrieval API"}

app.include_router(search.router, tags=["search"])
app.include_router(trake.router, prefix="/api/v1/trake", tags=["trake"])
app.include_router(ingest.router, prefix="/api/v1/ingest", tags=["ingest"])
app.include_router(media.router, tags=["media"])

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
