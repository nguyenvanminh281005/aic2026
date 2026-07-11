from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    PROJECT_NAME: str = "Video Retrieval"
    MILVUS_HOST: str = "localhost"
    MILVUS_PORT: int = 19530
    
    # Data Directories
    DATA_DIR: str = "/mnt/data/KHTN2023/data_aic"
    VIDEO_DIR: str = "/mnt/data/KHTN2023/data_aic"  # Default to data root
    FRAME_DIR: str = "/mnt/data/KHTN2023/data_aic/keyframes" # Default to keyframes subdir

    class Config:
        env_file = ".env"

settings = Settings()
