"""
Health check endpoints.

GET /health     — quick liveness check (no DB calls)
GET /health/db  — checks Neo4j + Qdrant connectivity
GET /health/ai  — verifies Anthropic API key works
"""

from fastapi import APIRouter
from pydantic import BaseModel

from ...config import get_settings
from ...core.anthropic_client import test_connection
from ...graph.neo4j_client import Neo4jClient
from ...vector.qdrant_client import QdrantClient

router = APIRouter()


class HealthResponse(BaseModel):
    status: str
    app: str
    version: str = "0.1.0"


@router.get("/health", response_model=HealthResponse)
def health_check():
    """Fast liveness check — just confirms the API server is running."""
    settings = get_settings()
    return HealthResponse(status="ok", app=settings.APP_NAME)


@router.get("/health/db")
def health_db():
    """Check Neo4j and Qdrant connectivity."""
    neo4j = Neo4jClient()
    qdrant = QdrantClient()

    neo4j_ok = neo4j.verify_connection()
    qdrant_ok = qdrant.verify_connection()

    return {
        "status": "ok" if neo4j_ok and qdrant_ok else "degraded",
        "neo4j": "connected" if neo4j_ok else "unreachable",
        "qdrant": "connected" if qdrant_ok else "unreachable",
        "neo4j_stats": neo4j.get_stats() if neo4j_ok else {},
        "qdrant_stats": qdrant.get_stats() if qdrant_ok else {},
    }


@router.get("/health/ai")
def health_ai():
    """Verify the Anthropic API key works."""
    return test_connection()
