from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    PROJECT_NAME: str = "Video Retrieval"
    MILVUS_HOST: str = "localhost"
    MILVUS_PORT: int = 19530
    
    # Data Directories (Absolute paths to avoid cwd issues)
    DATA_DIR: str = "./data_aic"
    VIDEO_DIR: str = "./data_aic"
    FRAME_DIR: str = "./data_aic/keyframes"

    class Config:
        env_file = ".env"

settings = Settings()
