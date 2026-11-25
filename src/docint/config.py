from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.6-flash"
    gemini_embed_model: str = "gemini-embedding-001"

    qdrant_url: str = ""
    qdrant_path: str = "data/qdrant"
    qdrant_api_key: str = ""
    embed_dim: int = 768

    data_dir: str = "data"

    reranker: Literal["flashrank", "cohere"] = "flashrank"
    cohere_api_key: str = ""

    colpali_mode: Literal["local", "remote"] = "remote"
    colpali_model: str = "vidore/colqwen2-v1.0"
    colpali_worker_url: str = "http://localhost:8001"

    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"

    api_keys: str = ""
    rate_limit_per_minute: int = 30

    @property
    def api_key_set(self) -> set[str]:
        return {k.strip() for k in self.api_keys.split(",") if k.strip()}


@lru_cache
def get_settings() -> Settings:
    return Settings()
