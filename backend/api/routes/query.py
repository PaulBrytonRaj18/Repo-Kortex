"""
Phase 3 stub — Query endpoint.

This file is a placeholder. Implement it in Phase 3.

Will expose:
    POST /api/query   — stream a GraphRAG answer via SSE

Integration checklist (Phase 3):
  1. Uncomment llama-index in requirements.txt and pip install
  2. Build backend/core/graph_rag_engine.py using LlamaIndex
  3. Implement the /api/query SSE streaming endpoint here
  4. Uncomment the router import in backend/main.py
"""

from fastapi import APIRouter

router = APIRouter()


@router.post("/query")
def query_stub():
    return {
        "status": "not_implemented",
        "message": "Phase 3 — GraphRAG query engine not yet built.",
        "next_step": "See README Phase 3 Integration Notes",
    }
