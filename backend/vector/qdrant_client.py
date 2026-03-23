"""
Qdrant Vector Database Client.

Handles storage and retrieval of semantic embeddings for functions
and classes. Works alongside Neo4j — Qdrant handles "what is
semantically similar?", Neo4j handles "who calls whom?".

The bridge between the two databases is the `node_id` field stored
in every Qdrant payload — it maps any vector result back to its
corresponding Neo4j node for graph traversal.

Phase integration:
  Phase 2 → write (upsert_functions / upsert_classes during ingestion)
  Phase 3 → read (search() used by LlamaIndex hybrid retriever)
  Phase 4 → search results serialized in /api/query responses
"""

from __future__ import annotations

import hashlib
import logging
import uuid
from typing import Any

from qdrant_client import QdrantClient as _QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchText,
    MatchValue,
    PointStruct,
    VectorParams,
)

from ..config import get_settings
from ..parser.models import ClassNode, FunctionNode
from .embedder import embed_batch, embed_text, make_class_text, make_function_text

logger = logging.getLogger(__name__)


def _stable_uuid(text: str) -> str:
    """
    Generate a deterministic UUID from any string.
    Qdrant requires point IDs to be UUIDs or integers.
    Using MD5 gives us a reproducible ID — re-ingesting the same
    function updates the existing point rather than creating a duplicate.
    """
    digest = hashlib.md5(text.encode()).hexdigest()
    return str(uuid.UUID(digest))


class QdrantClient:
    """
    Wrapper around the Qdrant Python client.

    Usage:
        client = QdrantClient()
        client.setup_collection()
        client.upsert_functions(func_list)
        results = client.search("authentication related functions")
    """

    def __init__(self) -> None:
        settings = get_settings()
        self._client = _QdrantClient(
            host=settings.QDRANT_HOST,
            port=settings.QDRANT_PORT,
        )
        self._collection = settings.QDRANT_COLLECTION
        self._dim = settings.EMBEDDING_DIM

    # ── Health ────────────────────────────────────────────────────

    def verify_connection(self) -> bool:
        """Returns True if Qdrant is reachable."""
        try:
            self._client.get_collections()
            return True
        except Exception as exc:
            logger.error(f"Qdrant connection failed: {exc}")
            return False

    # ── Collection management ─────────────────────────────────────

    def setup_collection(self) -> None:
        """
        Create the vector collection if it doesn't already exist.
        Safe to call on every startup.
        """
        existing = [c.name for c in self._client.get_collections().collections]
        if self._collection not in existing:
            self._client.create_collection(
                collection_name=self._collection,
                vectors_config=VectorParams(
                    size=self._dim,
                    distance=Distance.COSINE,   # Best for normalized text embeddings
                ),
            )
            logger.info(f"Created Qdrant collection '{self._collection}' (dim={self._dim})")
        else:
            logger.info(f"Qdrant collection '{self._collection}' already exists")

    # ── Write ─────────────────────────────────────────────────────

    def upsert_functions(self, functions: list[FunctionNode]) -> None:
        """
        Embed and store a list of FunctionNodes.
        Uses deterministic UUIDs so re-ingestion updates, not duplicates.
        """
        if not functions:
            return

        texts = [make_function_text(f) for f in functions]
        vectors = embed_batch(texts)

        points = [
            PointStruct(
                id=_stable_uuid(func.id),
                vector=vector,
                payload={
                    # node_id links back to Neo4j — critical for Phase 3
                    "node_id": func.id,
                    "name": func.name,
                    "type": "function",
                    "file_path": func.file_path,
                    "line_start": func.line_start,
                    "line_end": func.line_end,
                    "language": func.language,
                    "class_name": func.class_name,
                    "docstring": func.docstring,
                    "params": func.params,
                },
            )
            for func, vector in zip(functions, vectors)
        ]

        self._client.upsert(collection_name=self._collection, points=points)
        logger.debug(f"Upserted {len(points)} function embeddings")

    def upsert_classes(self, classes: list[ClassNode]) -> None:
        """Embed and store a list of ClassNodes."""
        if not classes:
            return

        texts = [make_class_text(c) for c in classes]
        vectors = embed_batch(texts)

        points = [
            PointStruct(
                id=_stable_uuid(cls.id),
                vector=vector,
                payload={
                    "node_id": cls.id,
                    "name": cls.name,
                    "type": "class",
                    "file_path": cls.file_path,
                    "line_start": cls.line_start,
                    "line_end": cls.line_end,
                    "language": cls.language,
                    "methods": cls.methods,
                    "bases": cls.bases,
                    "docstring": cls.docstring,
                },
            )
            for cls, vector in zip(classes, vectors)
        ]

        self._client.upsert(collection_name=self._collection, points=points)
        logger.debug(f"Upserted {len(points)} class embeddings")

    # ── Read ──────────────────────────────────────────────────────

    def search(
        self,
        query: str,
        limit: int = 10,
        entity_type: str | None = None,   # "function" | "class" | None
        file_prefix: str | None = None,   # Filter by repo path
    ) -> list[dict[str, Any]]:
        """
        Semantic search across all stored code entities.

        This is the primary read method used in Phase 3's hybrid retriever.
        The `node_id` in each result can be used to fetch graph context
        from Neo4j (cross-database linking).

        Args:
            query:       Natural language or code description to search for.
            limit:       Max number of results to return.
            entity_type: Optional filter — "function" or "class".
            file_prefix: Optional filter — only return results from files
                         whose path starts with this string (repo filtering).

        Returns:
            List of dicts with keys: score, node_id, name, type,
            file_path, line_start, line_end, docstring.
        """
        query_vector = embed_text(query)

        # Build optional filter
        must_conditions = []
        if entity_type:
            must_conditions.append(
                FieldCondition(key="type", match=MatchValue(value=entity_type))
            )
        if file_prefix:
            must_conditions.append(
                FieldCondition(key="file_path", match=MatchText(text=file_prefix))
            )

        search_filter = Filter(must=must_conditions) if must_conditions else None

        results = self._client.search(
            collection_name=self._collection,
            query_vector=query_vector,
            limit=limit,
            query_filter=search_filter,
            with_payload=True,
        )

        return [
            {
                "score": round(r.score, 4),
                "node_id": r.payload.get("node_id"),
                "name": r.payload.get("name"),
                "type": r.payload.get("type"),
                "file_path": r.payload.get("file_path"),
                "line_start": r.payload.get("line_start"),
                "line_end": r.payload.get("line_end"),
                "docstring": r.payload.get("docstring"),
                "class_name": r.payload.get("class_name"),
            }
            for r in results
        ]

    # ── Maintenance ───────────────────────────────────────────────

    def delete_by_repo(self, repo_path: str) -> None:
        """Remove all vectors whose file_path starts with repo_path."""
        self._client.delete(
            collection_name=self._collection,
            points_selector=FilterSelector(
                filter=Filter(
                    must=[
                        FieldCondition(
                            key="file_path",
                            match=MatchText(text=repo_path),
                        )
                    ]
                )
            ),
        )
        logger.info(f"Deleted Qdrant vectors for repo: {repo_path}")

    def get_stats(self) -> dict[str, Any]:
        """Return collection stats — useful for health checks."""
        try:
            info = self._client.get_collection(self._collection)
            return {
                "total_vectors": info.vectors_count,
                "indexed_vectors": info.indexed_vectors_count,
                "collection": self._collection,
                "dimension": self._dim,
            }
        except Exception:
            return {"total_vectors": 0, "collection": self._collection}
