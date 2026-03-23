"""
CodeAtlas AI — FastAPI Application Entry Point.

Run with:
    uvicorn backend.main:app --reload --port 8000

Phase integration:
  Phase 3 → add /api/query router here
  Phase 4 → add /api/repos router, background task queue
  Phase 5 → add CORS origin for your Vercel frontend URL
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .api.routes.health import router as health_router
from .api.routes.ingest import router as ingest_router
from .config import get_settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Startup / shutdown lifecycle.
    On startup: verify DB connections and initialise schemas.
    On shutdown: close Neo4j driver cleanly.
    """
    settings = get_settings()
    logger.info(f"Starting {settings.APP_NAME}")

    # Lazy import so startup doesn't fail if DBs aren't up yet
    from .graph.neo4j_client import Neo4jClient
    from .vector.qdrant_client import QdrantClient

    neo4j = Neo4jClient()
    qdrant = QdrantClient()

    if neo4j.verify_connection():
        neo4j.setup_schema()
        logger.info("Neo4j ready")
    else:
        logger.warning("Neo4j not reachable — start docker-compose first")

    if qdrant.verify_connection():
        qdrant.setup_collection()
        logger.info("Qdrant ready")
    else:
        logger.warning("Qdrant not reachable — start docker-compose first")

    yield

    neo4j.close()
    logger.info("Shutdown complete")


def create_app() -> FastAPI:
    settings = get_settings()

    app = FastAPI(
        title=settings.APP_NAME,
        description="Repository intelligence platform — GraphRAG over codebases",
        version="0.1.0",
        lifespan=lifespan,
    )

    # ── CORS ─────────────────────────────────────────────────────
    # Phase 5: replace "*" with your Vercel URL
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"] if settings.DEBUG else ["https://your-app.vercel.app"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Routers ──────────────────────────────────────────────────
    app.include_router(health_router, tags=["health"])
    app.include_router(ingest_router, prefix="/api", tags=["ingestion"])

    # Phase 3+ routers — uncomment as you build them:
    # from .api.routes.query  import router as query_router
    # from .api.routes.graph  import router as graph_router
    # from .api.routes.repos  import router as repos_router
    # app.include_router(query_router, prefix="/api", tags=["query"])
    # app.include_router(graph_router, prefix="/api", tags=["graph"])
    # app.include_router(repos_router, prefix="/api", tags=["repos"])

    return app


app = create_app()
