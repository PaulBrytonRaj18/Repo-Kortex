"""
Neo4j Graph Database Client.

Handles all reads and writes to the Neo4j graph database.
The graph stores the structural skeleton of the codebase:
  - Nodes:  Function, Class, File
  - Edges:  CALLS, CONTAINS, INHERITS, DEFINES

Phase integration:
  Phase 2 → write (upsert nodes + edges during ingestion)
  Phase 3 → read (get_blast_radius, get_subgraph for LlamaIndex retriever)
  Phase 4 → read (GET /api/graph/{nodeId} endpoint)
  Phase 5 → read (frontend force-directed graph visualization)
"""

from __future__ import annotations

import logging
from typing import Any

from neo4j import GraphDatabase
from neo4j.exceptions import ServiceUnavailable, AuthError

from ..config import get_settings
from ..parser.models import ClassNode, FunctionNode, ParseResult

logger = logging.getLogger(__name__)

# ── Schema setup queries ──────────────────────────────────────────
# Run once on startup to create indexes and uniqueness constraints.
# Constraints prevent duplicate nodes on re-ingestion (MERGE is safe).
SCHEMA_QUERIES: list[str] = [
    "CREATE CONSTRAINT function_id IF NOT EXISTS FOR (f:Function) REQUIRE f.id IS UNIQUE",
    "CREATE CONSTRAINT class_id IF NOT EXISTS FOR (c:Class) REQUIRE c.id IS UNIQUE",
    "CREATE CONSTRAINT file_path IF NOT EXISTS FOR (f:File) REQUIRE f.path IS UNIQUE",
    "CREATE INDEX function_name IF NOT EXISTS FOR (f:Function) ON (f.name)",
    "CREATE INDEX class_name IF NOT EXISTS FOR (c:Class) ON (c.name)",
    "CREATE INDEX function_file IF NOT EXISTS FOR (f:Function) ON (f.file_path)",
]


class Neo4jClient:
    """
    Thin wrapper around the Neo4j Python driver.

    Usage:
        client = Neo4jClient()
        client.setup_schema()
        client.upsert_function(func_node)
    """

    def __init__(self) -> None:
        settings = get_settings()
        self._driver = GraphDatabase.driver(
            settings.NEO4J_URI,
            auth=(settings.NEO4J_USER, settings.NEO4J_PASSWORD),
            max_connection_lifetime=300,
        )

    def close(self) -> None:
        self._driver.close()

    # ── Health ────────────────────────────────────────────────────

    def verify_connection(self) -> bool:
        """Returns True if Neo4j is reachable and credentials are valid."""
        try:
            self._driver.verify_connectivity()
            return True
        except (ServiceUnavailable, AuthError) as exc:
            logger.error(f"Neo4j connection failed: {exc}")
            return False

    # ── Schema ────────────────────────────────────────────────────

    def setup_schema(self) -> None:
        """Create constraints and indexes. Safe to call multiple times."""
        with self._driver.session() as session:
            for query in SCHEMA_QUERIES:
                try:
                    session.run(query)
                except Exception as exc:
                    # Constraints may already exist — that's fine
                    logger.debug(f"Schema query skipped (already exists?): {exc}")
        logger.info("Neo4j schema ready")

    # ── Write: Nodes ──────────────────────────────────────────────

    def create_file_node(self, file_path: str, language: str) -> None:
        """MERGE a File node. Safe to call repeatedly."""
        with self._driver.session() as session:
            session.run(
                "MERGE (f:File {path: $path}) SET f.language = $language",
                path=file_path,
                language=language,
            )

    def upsert_function(self, func: FunctionNode) -> None:
        """
        MERGE a Function node and connect it to its File node.
        Using MERGE means re-ingestion updates properties rather than
        creating duplicates.
        """
        with self._driver.session() as session:
            session.run(
                """
                MERGE (fn:Function {id: $id})
                SET fn.name       = $name,
                    fn.file_path  = $file_path,
                    fn.line_start = $line_start,
                    fn.line_end   = $line_end,
                    fn.params     = $params,
                    fn.docstring  = $docstring,
                    fn.language   = $language,
                    fn.class_name = $class_name
                WITH fn
                MATCH (file:File {path: $file_path})
                MERGE (file)-[:CONTAINS]->(fn)
                """,
                id=func.id,
                name=func.name,
                file_path=func.file_path,
                line_start=func.line_start,
                line_end=func.line_end,
                params=func.params,
                docstring=func.docstring,
                language=func.language,
                class_name=func.class_name,
            )

    def upsert_class(self, cls: ClassNode) -> None:
        """MERGE a Class node and connect it to its File node."""
        with self._driver.session() as session:
            session.run(
                """
                MERGE (c:Class {id: $id})
                SET c.name       = $name,
                    c.file_path  = $file_path,
                    c.line_start = $line_start,
                    c.line_end   = $line_end,
                    c.methods    = $methods,
                    c.bases      = $bases,
                    c.docstring  = $docstring,
                    c.language   = $language
                WITH c
                MATCH (file:File {path: $file_path})
                MERGE (file)-[:CONTAINS]->(c)
                """,
                id=cls.id,
                name=cls.name,
                file_path=cls.file_path,
                line_start=cls.line_start,
                line_end=cls.line_end,
                methods=cls.methods,
                bases=cls.bases,
                docstring=cls.docstring,
                language=cls.language,
            )

    # ── Write: Edges ──────────────────────────────────────────────

    def create_calls_edges(self, parse_results: list[ParseResult]) -> int:
        """
        Create CALLS edges between Function nodes.

        We resolve by name: if authenticate() calls verify(), we find
        the Function node named 'verify' and draw an edge.

        Returns the number of edges created.
        """
        # Build a name → list[id] lookup from all parsed results
        name_to_ids: dict[str, list[str]] = {}
        for result in parse_results:
            for func in result.functions:
                name_to_ids.setdefault(func.name, []).append(func.id)

        edges_created = 0
        with self._driver.session() as session:
            for result in parse_results:
                for func in result.functions:
                    for called_name in func.calls:
                        if called_name not in name_to_ids:
                            continue
                        for target_id in name_to_ids[called_name]:
                            if target_id == func.id:
                                continue   # Skip self-references
                            session.run(
                                """
                                MATCH (caller:Function {id: $caller_id})
                                MATCH (callee:Function {id: $callee_id})
                                MERGE (caller)-[:CALLS]->(callee)
                                """,
                                caller_id=func.id,
                                callee_id=target_id,
                            )
                            edges_created += 1

        logger.info(f"Created {edges_created} CALLS edges")
        return edges_created

    def create_inherits_edges(self, parse_results: list[ParseResult]) -> None:
        """Create INHERITS edges between Class nodes."""
        with self._driver.session() as session:
            for result in parse_results:
                for cls in result.classes:
                    for base_name in cls.bases:
                        session.run(
                            """
                            MATCH (child:Class {id: $child_id})
                            MATCH (parent:Class {name: $base_name})
                            MERGE (child)-[:INHERITS]->(parent)
                            """,
                            child_id=cls.id,
                            base_name=base_name,
                        )

    # ── Read: Queries (used heavily in Phase 3) ───────────────────

    def get_blast_radius(
        self,
        function_name: str,
        max_depth: int = 5,
    ) -> dict[str, Any]:
        """
        Find every function that (directly or transitively) calls
        `function_name`, up to `max_depth` hops away.

        This is the core query behind Blast-Radius Analysis.

        Returns:
            {
                "target": "authenticate",
                "callers": [
                    {
                        "id": "...",
                        "name": "login_view",
                        "file_path": "views/auth.py",
                        "line_start": 45,
                        "line_end": 60,
                        "depth": 1,
                        "risk": "high"
                    },
                    ...
                ]
            }
        """
        with self._driver.session() as session:
            result = session.run(
                """
                MATCH (target:Function {name: $name})
                MATCH path = (target)<-[:CALLS*1..$depth]-(caller:Function)
                RETURN
                    caller.id         AS id,
                    caller.name       AS name,
                    caller.file_path  AS file_path,
                    caller.line_start AS line_start,
                    caller.line_end   AS line_end,
                    length(path)      AS depth
                ORDER BY depth, caller.file_path
                """,
                name=function_name,
                depth=max_depth,
            )

            callers = []
            seen_ids: set[str] = set()
            for record in result:
                node_id = record["id"]
                if node_id in seen_ids:
                    continue
                seen_ids.add(node_id)
                depth = record["depth"]
                callers.append({
                    "id": node_id,
                    "name": record["name"],
                    "file_path": record["file_path"],
                    "line_start": record["line_start"],
                    "line_end": record["line_end"],
                    "depth": depth,
                    # Risk decreases with distance from the changed function
                    "risk": "high" if depth == 1 else "medium" if depth <= 3 else "low",
                })

        return {"target": function_name, "callers": callers}

    def get_subgraph(
        self,
        node_id: str,
        depth: int = 2,
    ) -> dict[str, Any]:
        """
        Return a subgraph (nodes + edges) centered on `node_id`.
        Used by:
          - Phase 4: GET /api/graph/{nodeId} endpoint
          - Phase 5: D3 force-directed graph visualization

        Returns:
            {
                "nodes": [{"id": ..., "name": ..., "file_path": ...}, ...],
                "edges": [{"source": ..., "target": ...}, ...]
            }
        """
        with self._driver.session() as session:
            # Get all nodes within `depth` CALLS hops of the target
            nodes_result = session.run(
                """
                MATCH (start:Function {id: $node_id})
                MATCH (start)-[:CALLS*0..$depth]-(connected:Function)
                RETURN DISTINCT
                    connected.id         AS id,
                    connected.name       AS name,
                    connected.file_path  AS file_path,
                    connected.line_start AS line_start,
                    connected.line_end   AS line_end
                """,
                node_id=node_id,
                depth=depth,
            )
            nodes = [
                {
                    "id": r["id"],
                    "name": r["name"],
                    "file_path": r["file_path"],
                    "line_start": r["line_start"],
                    "line_end": r["line_end"],
                    # Mark the anchor node for the frontend to highlight it
                    "is_anchor": r["id"] == node_id,
                }
                for r in nodes_result
                if r["id"] is not None
            ]

            if not nodes:
                return {"nodes": [], "edges": []}

            node_ids = [n["id"] for n in nodes]

            # Get all CALLS edges between those nodes
            edges_result = session.run(
                """
                MATCH (a:Function)-[:CALLS]->(b:Function)
                WHERE a.id IN $node_ids AND b.id IN $node_ids
                RETURN a.id AS source, b.id AS target
                """,
                node_ids=node_ids,
            )
            edges = [
                {"source": r["source"], "target": r["target"]}
                for r in edges_result
            ]

        return {"nodes": nodes, "edges": edges}

    def get_direct_callees(self, function_name: str) -> list[dict[str, Any]]:
        """
        Return all functions that `function_name` directly calls.
        Used in Phase 3 for context-aware scaffolding (show examples
        of how similar functions are structured).
        """
        with self._driver.session() as session:
            result = session.run(
                """
                MATCH (caller:Function {name: $name})-[:CALLS]->(callee:Function)
                RETURN
                    callee.id         AS id,
                    callee.name       AS name,
                    callee.file_path  AS file_path,
                    callee.line_start AS line_start,
                    callee.line_end   AS line_end,
                    callee.docstring  AS docstring
                """,
                name=function_name,
            )
            return [dict(r) for r in result]

    def search_by_name(self, name_fragment: str, limit: int = 10) -> list[dict[str, Any]]:
        """
        Find Function and Class nodes whose name contains `name_fragment`.
        Used in Phase 3 to extract anchor entities from a query.
        """
        with self._driver.session() as session:
            result = session.run(
                """
                MATCH (n)
                WHERE (n:Function OR n:Class)
                  AND toLower(n.name) CONTAINS toLower($fragment)
                RETURN
                    n.id         AS id,
                    n.name       AS name,
                    n.file_path  AS file_path,
                    n.line_start AS line_start,
                    n.line_end   AS line_end,
                    labels(n)[0] AS type
                LIMIT $limit
                """,
                fragment=name_fragment,
                limit=limit,
            )
            return [dict(r) for r in result]

    # ── Maintenance ───────────────────────────────────────────────

    def clear_repo(self, repo_path: str) -> None:
        """
        Remove all nodes associated with a repository path.
        Called before re-ingestion if `clear_existing=True`.
        """
        with self._driver.session() as session:
            session.run(
                """
                MATCH (n)
                WHERE (n:Function OR n:Class) AND n.file_path STARTS WITH $prefix
                DETACH DELETE n
                """,
                prefix=repo_path,
            )
            session.run(
                """
                MATCH (f:File)
                WHERE f.path STARTS WITH $prefix
                DETACH DELETE f
                """,
                prefix=repo_path,
            )
        logger.info(f"Cleared Neo4j nodes for repo: {repo_path}")

    def get_stats(self) -> dict[str, int]:
        """Return node and edge counts — useful for health checks."""
        with self._driver.session() as session:
            result = session.run(
                """
                MATCH (f:Function) WITH count(f) AS fns
                MATCH (c:Class)    WITH fns, count(c) AS cls
                MATCH (fi:File)    WITH fns, cls, count(fi) AS files
                MATCH ()-[r:CALLS]->() WITH fns, cls, files, count(r) AS calls
                RETURN fns, cls, files, calls
                """
            )
            record = result.single()
            if record:
                return {
                    "functions": record["fns"],
                    "classes": record["cls"],
                    "files": record["files"],
                    "calls_edges": record["calls"],
                }
        return {"functions": 0, "classes": 0, "files": 0, "calls_edges": 0}
