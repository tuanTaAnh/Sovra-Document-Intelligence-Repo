from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "Sovra Document Intelligence API"
    app_version: str = "0.1.0"

    host: str = "0.0.0.0"
    port: int = 8005

    storage_dir: str = "storage"
    upload_dir: str = "storage/uploads"
    index_dir: str = "storage/indexes"
    profile_dir: str = "storage/profiles"

    allowed_extensions: str = ".pdf,.docx,.txt,.md"
    max_file_size_mb: int = 25

    chunk_size_chars: int = 1600
    chunk_overlap_chars: int = 200
    retrieval_top_k: int = 5
    analysis_context_chars: int = 12000

    ollama_base_url: str = "http://127.0.0.1:11434"
    embedding_model: str = "nomic-embed-text"
    llm_model: str = "qwen3:4b"
    ollama_timeout_seconds: float = 180.0
    llm_temperature: float = 0.1
    llm_num_predict: int = 1024
    llm_num_ctx: int = 8192
    ollama_think: bool = False
    debug_llm: bool = False
    llm_log_preview_chars: int = 4000

    cors_allowed_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    analysis_prompt_template_path: str = "app/prompts/document_analysis_prompt.txt"
    qa_prompt_template_path: str = "app/prompts/document_qa_prompt.txt"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="SOVRA_DOCUMENT_",
        extra="ignore",
    )

    @property
    def allowed_extension_set(self) -> set[str]:
        return {
            extension.strip().lower()
            for extension in self.allowed_extensions.split(",")
            if extension.strip()
        }

    @property
    def max_file_size_bytes(self) -> int:
        return self.max_file_size_mb * 1024 * 1024

    @property
    def upload_path(self) -> Path:
        return Path(self.upload_dir)

    @property
    def index_path(self) -> Path:
        return Path(self.index_dir)

    @property
    def profile_path(self) -> Path:
        return Path(self.profile_dir)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def get_cors_allowed_origins(settings: Settings) -> list[str]:
    return [
        origin.strip()
        for origin in settings.cors_allowed_origins.split(",")
        if origin.strip()
    ]
