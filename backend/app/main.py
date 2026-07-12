from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from backend.app.api.v1.endpoints import search, ingest, media
from backend.app.core.config import settings
from backend.app.services.ai.siglip import siglip_service
from backend.app.services.ai.beit3 import beit3_service
from backend.app.services.ai.ocr import ocr_service
from backend.app.services.ai.asr import asr_service
from backend.app.db.milvus_ops import milvus_service

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load models on startup
    siglip_service.load_model()
    beit3_service.load_model()
    ocr_service.load_model()  
    asr_service.load_model()
    
    # Connect to DB
    try:
        milvus_service.connect()
        milvus_service.create_collection() # Ensure collection exists
    except Exception as e:
        pass # Logged inside service, don't crash app if DB is offline temporarily
        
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
)

@app.get("/")
async def root():
    return {"message": "Welcome to Video Retrieval API"}

app.include_router(search.router, tags=["search"])
app.include_router(ingest.router, prefix="/api/v1/ingest", tags=["ingest"])
app.include_router(media.router, tags=["media"])

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
