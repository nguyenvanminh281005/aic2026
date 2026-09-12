from pathlib import Path
from pydantic_settings import BaseSettings

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent

class Settings(BaseSettings):
    PROJECT_NAME: str = "Video Retrieval"
    MILVUS_HOST: str = "localhost"
    MILVUS_PORT: int = 19530
    
    # Data Directories (Absolute paths relative to PROJECT_ROOT)
    DATA_DIR: str = str(PROJECT_ROOT / "data_aic")
    VIDEO_DIR: str = str(PROJECT_ROOT / "data_aic")
    FRAME_DIR: str = str(PROJECT_ROOT / "data_aic" / "keyframes")

    class Config:
        env_file = ".env"

settings = Settings()

