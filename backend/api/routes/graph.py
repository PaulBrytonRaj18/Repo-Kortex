"""
Phase 3/4 stub — Graph visualization endpoint.

Will expose:
    GET /api/graph/{nodeId}   — return blast-radius subgraph JSON for D3
"""

from fastapi import APIRouter

router = APIRouter()


@router.get("/graph/{node_id}")
def graph_stub(node_id: str):
    # Phase 4: replace with Neo4jClient().get_subgraph(node_id)
    return {
        "status": "not_implemented",
        "node_id": node_id,
        "message": "Phase 4 — graph endpoint not yet wired.",
    }
