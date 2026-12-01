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

    chunk_size: int = 900
    chunk_overlap: int = 150
    retrieval_pool: int = 20
    balance_docs: bool = True
    min_per_doc: int = 2
    rerank_enabled: bool = False  # MS-MARCO cross-encoders lowered MRR vs plain RRF on our corpus
    rerank_model: str = "ms-marco-TinyBERT-L-2-v2"
    rerank_blend: bool = False

    data_dir: str = "data"

    reranker: Literal["flashrank", "cohere"] = "flashrank"
    cohere_api_key: str = ""

    colpali_mode: Literal["local", "remote"] = "remote"
    colpali_model: str = "vidore/colqwen2-v1.0"
    colpali_worker_url: str = "http://localhost:8001"

    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"
    trace_content: bool = True  # False keeps prompts, questions and answers out of traces

    # USD per 1M tokens; 0 on the free tier. Set to your model's price to get real cost figures.
    price_input_per_mtok: float = 0.0
    price_output_per_mtok: float = 0.0

    api_keys: str = ""
    rate_limit_per_minute: int = 30

    @property
    def api_key_set(self) -> set[str]:
        return {k.strip() for k in self.api_keys.split(",") if k.strip()}


@lru_cache
def get_settings() -> Settings:
    return Settings()
