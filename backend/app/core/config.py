from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    PROJECT_NAME: str = "Video Retrieval"
    MILVUS_HOST: str = "localhost"
    MILVUS_PORT: int = 19530
    
    # Data Directories (Absolute paths to avoid cwd issues)
    DATA_DIR: str = "/mnt/data/KHTN2023/AIC2026/data_aic"
    VIDEO_DIR: str = "/mnt/data/KHTN2023/AIC2026/data_aic"
    FRAME_DIR: str = "/mnt/data/KHTN2023/AIC2026/data_aic/keyframes"

    class Config:
        env_file = ".env"

settings = Settings()
