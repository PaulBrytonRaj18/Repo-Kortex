"""
backend/config.py
─────────────────
Single source of truth for all configuration.
Reads from environment variables / .env file using pydantic-settings.

Why pydantic-settings?
  - Type-safe: wrong value types raise an error at startup, not mid-run
  - One place to change settings: edit .env, restart server
  - Easy to add new config in later phases without refactoring

Usage anywhere in the codebase:
    from backend.config import settings
    print(settings.neo4j_uri)
"""

from functools import lru_cache
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    All CodeAtlas configuration, loaded from environment / .env file.
    Defaults are set to match docker-compose.yml so things work
    out of the box with no manual configuration.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",           # silently ignore unknown env vars
    )

    # ── App ──────────────────────────────────────────────────
    app_name: str = "CodeAtlas AI"
    debug: bool = True
    log_level: str = "INFO"

    # ── Anthropic ────────────────────────────────────────────
    anthropic_api_key: str = Field(..., description="Required: Anthropic API key")
    # Phase 3+ will use this model for reasoning
    claude_model: str = "claude-sonnet-4-20250514"

    # ── Neo4j ────────────────────────────────────────────────
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_username: str = "neo4j"
    neo4j_password: str = "codeatlas123"
    # How long to wait for a Neo4j connection before giving up
    neo4j_connection_timeout: int = 30

    # ── Qdrant ───────────────────────────────────────────────
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_collection: str = "codeatlas_functions"

    # ── Embeddings ───────────────────────────────────────────
    # "dummy"  → hash-based vectors, works with no extra API key (Phase 1 & 2)
    # "openai" → text-embedding-3-small, add OPENAI_API_KEY to .env
    # "local"  → sentence-transformers/all-MiniLM-L6-v2, free & local
    embedding_provider: str = "dummy"
    embedding_dim: int = 384          # must match the provider's actual output dim
    embedding_model: str = "text-embedding-3-small"
    openai_api_key: str = ""          # only needed for embedding_provider=openai

    # ── Parser ───────────────────────────────────────────────
    # Languages Tree-sitter will parse during ingestion
    supported_languages: list[str] = ["python", "javascript", "typescript"]
    # File extensions → Tree-sitter language name mapping
    # Extended in Phase 2; easy to add more here later
    extension_to_language: dict[str, str] = {
        ".py":  "python",
        ".js":  "javascript",
        ".jsx": "javascript",
        ".ts":  "typescript",
        ".tsx": "typescript",
    }

    # ── Ingestion ────────────────────────────────────────────
    # Directories to skip during repo walks
    ignored_dirs: list[str] = [
        ".git", ".venv", "venv", "env", "node_modules",
        "__pycache__", ".pytest_cache", "dist", "build",
        ".mypy_cache", ".ruff_cache",
    ]
    # Max file size to parse (skip huge generated files)
    max_file_size_bytes: int = 500_000   # 500 KB


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    Returns the singleton Settings instance.
    Cached so .env is only read once per process.
    """
    return Settings()


# Convenience export — use `from backend.config import settings` everywhere
settings = get_settings()
