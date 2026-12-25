from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BACKEND_DIR.parent


class Settings(BaseSettings):
    """Runtime configuration. Every field can be overridden by an environment variable."""

    model_config = SettingsConfigDict(env_file=BACKEND_DIR / ".env", extra="ignore")

    MILVUS_HOST: str = "localhost"
    MILVUS_PORT: int = 19530
    COLLECTION: str = "aic2026_fused"

    DATA_DIR: Path = PROJECT_ROOT / "data_aic"
    # Only these video groups are indexed (comma separated).
    VIDEO_GROUPS: str = "L21,L22,L24,L25"

    SIGLIP_MODEL: str = "google/siglip2-so400m-patch14-384"
    SIGLIP_DIM: int = 1152
    # Second encoder, fused with SigLIP2 (see services/fusion.py).
    PE_MODEL: str = "hf-hub:timm/PE-Core-L-14-336"
    PE_DIM: int = 1024
    # Weight of SigLIP2 in the fused score; PE-Core gets the rest.
    SIGLIP_WEIGHT: float = 0.6
    EMBEDDING_BATCH_SIZE: int = 32

    # Vietnamese prompts are translated to English, the language SigLIP2 matches best,
    # and the two text embeddings are mixed with this weight on the translation.
    TRANSLATE_QUERIES: bool = True
    TRANSLATION_MODEL: str = "VietAI/envit5-translation"
    TRANSLATION_WEIGHT: float = 0.7

    # Vietnamese typed without accents gets them back before translation (services/diacritics.py).
    RESTORE_DIACRITICS: bool = True
    DIACRITIC_MODEL: str = "nrl-ai/vn-diacritic-vit5-base"

    # Prompts with several sentences are also matched sentence by sentence (services/sentence_context.py).
    SENTENCE_CONTEXT: bool = True

    # GPU models are unloaded after this many minutes without requests (0 keeps them loaded).
    MODEL_IDLE_MINUTES: float = 15

    # Origins allowed to call the API directly from a browser (comma separated).
    # Not needed when the frontend proxies /api, which is the default setup.
    CORS_ORIGINS: str = "http://localhost:3000"
    MAX_UPLOAD_MB: int = 10
    # A small file can hold a huge picture; this caps the memory needed to open one.
    MAX_IMAGE_MEGAPIXELS: float = 50

    # Decoding videos for exact TRAKE frames takes about a minute per search and scored lower
    # than keyframes, so the API refuses it unless this is on.
    TRAKE_REFINE: bool = False

    # Limits on GPU searches (core/traffic.py). An image search counts as 2, TRAKE as 5.
    RATE_LIMIT_PER_MINUTE: int = 60  # per client; 0 turns it off
    MAX_REQUESTS_PER_CLIENT: int = 8  # in progress at once
    MAX_RUNNING_REQUESTS: int = 4  # besides one TRAKE search
    MAX_WAITING_REQUESTS: int = 24
    MAX_WAIT_SECONDS: float = 20

    # Who requested what: one JSON line per request, one file per day (core/request_log.py).
    REQUEST_LOG: bool = True
    REQUEST_LOG_DIR: Path = PROJECT_ROOT / "logs" / "requests"
    # Days and timestamps are in this zone.
    REQUEST_LOG_TIMEZONE: str = "Asia/Ho_Chi_Minh"
    # Files older than this many days are deleted (0 keeps them all).
    REQUEST_LOG_RETENTION_DAYS: int = 365

    @property
    def keyframe_dir(self) -> Path:
        return self.DATA_DIR / "keyframes"

    @property
    def embedding_dir(self) -> Path:
        return self.DATA_DIR / "embeddings" / "siglip2"

    @property
    def pe_embedding_dir(self) -> Path:
        return self.DATA_DIR / "embeddings" / "pe_core"

    @property
    def fusion_stats_path(self) -> Path:
        return self.DATA_DIR / "embeddings" / "fusion_stats.npz"

    @property
    def headlines_path(self) -> Path:
        return self.DATA_DIR / "text" / "headlines.json"

    @property
    def slides_path(self) -> Path:
        return self.DATA_DIR / "text" / "slides.json"

    @property
    def fused_dim(self) -> int:
        return self.SIGLIP_DIM + self.PE_DIM

    @property
    def video_groups(self) -> list[str]:
        return split_csv(self.VIDEO_GROUPS)

    @property
    def cors_origins(self) -> list[str]:
        return split_csv(self.CORS_ORIGINS)


def split_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


settings = Settings()
