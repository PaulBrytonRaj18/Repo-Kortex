"""
Embedding engine for CodeAtlas.

Converts function/class text representations into dense vectors
for storage in Qdrant. Uses sentence-transformers locally — no
API key required, no external calls.

Default model: all-MiniLM-L6-v2
  - Size:       ~90 MB (downloaded once on first run)
  - Dimensions: 384
  - Speed:      ~2000 texts/sec on CPU

Phase 3+ upgrade path:
  To switch to OpenAI text-embedding-3-small (1536 dims):
  1. pip install openai
  2. Update EMBEDDING_MODEL_NAME=text-embedding-3-small
  3. Update EMBEDDING_DIM=1536
  4. Update OPENAI_API_KEY in .env
  5. Swap get_model() to use OpenAI client
  The rest of the pipeline is dimension-agnostic.
"""

from __future__ import annotations

import logging
from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer

from ..config import get_settings
from ..parser.models import ClassNode, FunctionNode

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_model() -> SentenceTransformer:
    """
    Load and cache the embedding model.
    First call downloads the model (~90 MB). Subsequent calls are instant.
    """
    settings = get_settings()
    model_name = settings.EMBEDDING_MODEL_NAME
    logger.info(f"Loading embedding model: {model_name} (first run downloads ~90 MB)")
    model = SentenceTransformer(model_name)
    logger.info("Embedding model loaded")
    return model


def embed_text(text: str) -> list[float]:
    """Embed a single string. Returns a normalized float list."""
    model = get_model()
    vector: np.ndarray = model.encode(
        text,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return vector.tolist()


def embed_batch(texts: list[str], batch_size: int = 64) -> list[list[float]]:
    """
    Embed a list of strings efficiently using batching.
    Returns a list of normalized float lists.
    """
    if not texts:
        return []
    model = get_model()
    vectors: np.ndarray = model.encode(
        texts,
        normalize_embeddings=True,
        batch_size=batch_size,
        show_progress_bar=len(texts) > 100,
    )
    return vectors.tolist()


# ── Text representation helpers ───────────────────────────────────
# These functions control what text gets embedded for each entity.
# The quality of these representations directly affects search quality.

def make_function_text(func: FunctionNode) -> str:
    """
    Build a rich text representation of a function for embedding.

    We combine: name, params, class context, docstring, and call list.
    This gives the embedding model enough signal to distinguish
    'authenticate_user' from 'load_stylesheet' even if they're
    in the same file.
    """
    parts: list[str] = [f"function {func.name}"]

    if func.class_name:
        parts.append(f"method of class {func.class_name}")

    if func.params:
        parts.append(f"parameters: {', '.join(func.params)}")

    if func.docstring:
        # Truncate long docstrings to avoid token overflow
        doc = func.docstring[:300].replace("\n", " ")
        parts.append(doc)

    # Top calls give context about what this function does
    if func.calls:
        top_calls = func.calls[:8]
        parts.append(f"calls: {', '.join(top_calls)}")

    return " | ".join(parts)


def make_class_text(cls: ClassNode) -> str:
    """Build a text representation of a class for embedding."""
    parts: list[str] = [f"class {cls.name}"]

    if cls.bases:
        parts.append(f"extends: {', '.join(cls.bases)}")

    if cls.methods:
        parts.append(f"methods: {', '.join(cls.methods[:10])}")

    if cls.docstring:
        doc = cls.docstring[:300].replace("\n", " ")
        parts.append(doc)

    return " | ".join(parts)
