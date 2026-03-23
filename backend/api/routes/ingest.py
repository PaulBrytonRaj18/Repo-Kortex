"""
Ingestion API endpoints.

POST /api/ingest/repo   — ingest a local repo path (Phase 2)
POST /api/ingest/file   — ingest a single file (Phase 4 incremental)
GET  /api/ingest/stats  — get current DB stats

Phase 4 upgrade: Add background job queue (e.g. Redis + ARQ) so
large repos don't time out the HTTP request. The progress_callback
pattern in IngestionPipeline is already wired for SSE streaming.
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ...parser.ingestion import IngestionPipeline
from ...parser.models import IngestionSummary
from ...graph.neo4j_client import Neo4jClient
from ...vector.qdrant_client import QdrantClient

router = APIRouter()


class IngestRepoRequest(BaseModel):
    repo_path: str
    clear_existing: bool = False


class IngestFileRequest(BaseModel):
    file_path: str


@router.post("/ingest/repo", response_model=IngestionSummary)
def ingest_repo(request: IngestRepoRequest):
    """
    Parse and index a local repository.

    Phase 4 upgrade: accept a GitHub URL here, clone it first,
    then pass the local clone path to the pipeline.
    """
    try:
        pipeline = IngestionPipeline()
        pipeline.setup()
        summary = pipeline.ingest_repository(
            repo_path=request.repo_path,
            clear_existing=request.clear_existing,
        )
        return summary
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Path not found: {request.repo_path}")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/ingest/file")
def ingest_file(request: IngestFileRequest):
    """Incrementally ingest a single source file."""
    try:
        pipeline = IngestionPipeline()
        return pipeline.ingest_file(request.file_path)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/ingest/stats")
def get_stats():
    """Return current counts of indexed nodes and vectors."""
    neo4j = Neo4jClient()
    qdrant = QdrantClient()
    return {
        "graph": neo4j.get_stats(),
        "vectors": qdrant.get_stats(),
    }
