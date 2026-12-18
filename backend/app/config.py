"""Central configuration.

Every knob that affects RAG quality lives here so you can experiment by
editing `.env` (locally) or the environment variables (on Vercel) instead of
changing code.
"""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=BACKEND_DIR / ".env", extra="ignore")

    # LLM
    llm_provider: str = "openrouter"  # openrouter | openai
    llm_model: str = "meta/muse-ember-1.1:free"
    # OpenRouter only: comma-separated backups tried automatically if the main model's
    # upstream provider errors or is rate-limited. Keep them free (":free" or openrouter/free)
    # because fallbacks to paid models are billed. OpenRouter accepts at most 3 models total.
    llm_fallback_models: str = "openrouter/free"
    # OpenRouter only: comma-separated provider slugs to never use. Some hosts block
    # certain countries (e.g. Meta's own host: "not available in your region").
    openrouter_ignore_providers: str = ""
    llm_temperature: float = 0.0
    openrouter_api_key: str | None = None
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openai_api_key: str | None = None

    # Chunking & retrieval
    chunk_size: int = 1000
    chunk_overlap: int = 200
    top_k: int = 4

    # Vector database (Weaviate Cloud). It creates the embeddings itself.
    weaviate_url: str | None = None
    weaviate_api_key: str | None = None
    # Weaviate Embeddings model, fixed when the collection is created.
    # Alternative (English only, smaller): Snowflake/snowflake-arctic-embed-m-v1.5
    weaviate_embedding_model: str = "Snowflake/snowflake-arctic-embed-l-v2.0"
    collection_name: str = "documents"

    # CORS: the frontend's origin(s), comma-separated
    cors_origins: str = "http://localhost:3000"

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
