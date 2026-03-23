"""
Ingestion Pipeline Orchestrator.

This is the glue between the parser, Neo4j, and Qdrant.
It runs the full ingestion flow in the correct order:

  1. Parse all source files with Tree-sitter
  2. Store File/Function/Class nodes in Neo4j
  3. Create CALLS and INHERITS edges in Neo4j
  4. Embed all functions/classes and store in Qdrant

Designed to be called from multiple entry points:
  - scripts/ingest.py (Phase 1/2 CLI tool)
  - POST /api/ingest (Phase 4 FastAPI endpoint)
  - Phase 3 LlamaIndex pipeline (on-demand ingestion)

The `progress_callback` parameter lets Phase 4 stream
real-time progress updates to the frontend via SSE.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Callable

from ..graph.neo4j_client import Neo4jClient
from ..parser.ast_walker import parse_repository, parse_file
from ..parser.models import IngestionSummary, ParseResult
from ..vector.qdrant_client import QdrantClient

logger = logging.getLogger(__name__)

# Callback type: (current: int, total: int, message: str) -> None
ProgressCallback = Callable[[int, int, str], None]

# Number of functions/classes to embed per batch.
# Larger = faster, more memory. 50 is safe for most machines.
EMBED_BATCH_SIZE = 50


class IngestionPipeline:
    """
    Orchestrates the full repo → Neo4j + Qdrant ingestion pipeline.

    Usage:
        pipeline = IngestionPipeline()
        pipeline.setup()   # create schemas / collections once
        summary = pipeline.ingest_repository("/path/to/repo")
        print(summary.functions_found)
    """

    def __init__(self) -> None:
        self.neo4j = Neo4jClient()
        self.qdrant = QdrantClient()

    def setup(self) -> None:
        """
        Initialize Neo4j schema (constraints + indexes) and
        Qdrant collection. Safe to call multiple times.
        """
        self.neo4j.setup_schema()
        self.qdrant.setup_collection()

    def ingest_repository(
        self,
        repo_path: str,
        clear_existing: bool = False,
        progress_callback: ProgressCallback | None = None,
    ) -> IngestionSummary:
        """
        Full ingestion pipeline for a repository directory.

        Args:
            repo_path:         Absolute or relative path to the repo.
            clear_existing:    If True, delete existing data for this
                               repo before re-ingesting. Use this when
                               you want a clean slate after major changes.
            progress_callback: Optional callable(current, total, message).
                               Phase 4 passes an SSE emitter here so the
                               frontend can show a real-time progress bar.

        Returns:
            IngestionSummary with stats about what was indexed.
        """
        start = time.time()
        repo_path = str(Path(repo_path).resolve())
        errors: list[str] = []

        def emit(current: int, total: int, msg: str) -> None:
            logger.info(f"[{current}/{total}] {msg}")
            if progress_callback:
                progress_callback(current, total, msg)

        emit(0, 100, f"Starting ingestion of: {repo_path}")

        # ── Step 0: Optionally clear existing data ────────────────
        if clear_existing:
            emit(2, 100, "Clearing existing data for this repo...")
            self.neo4j.clear_repo(repo_path)
            self.qdrant.delete_by_repo(repo_path)

        # ── Step 1: Parse all source files ────────────────────────
        emit(5, 100, "Scanning and parsing source files...")
        parse_results: list[ParseResult] = parse_repository(repo_path)
        total_files = len(parse_results)

        if total_files == 0:
            return IngestionSummary(
                repo_path=repo_path,
                files_parsed=0,
                functions_found=0,
                classes_found=0,
                imports_found=0,
                elapsed_seconds=round(time.time() - start, 2),
                status="empty",
                errors=["No supported source files found in the given path"],
            )

        emit(15, 100, f"Found {total_files} source files. Storing to graph database...")

        # ── Step 2: Write nodes to Neo4j ──────────────────────────
        total_functions = 0
        total_classes = 0
        total_imports = 0

        for i, result in enumerate(parse_results):
            try:
                self.neo4j.create_file_node(result.file_path, result.language)

                for func in result.functions:
                    self.neo4j.upsert_function(func)

                for cls in result.classes:
                    self.neo4j.upsert_class(cls)

                total_functions += len(result.functions)
                total_classes += len(result.classes)
                total_imports += len(result.imports)

                if result.parse_errors:
                    errors.extend(
                        f"{result.file_path}: {e}" for e in result.parse_errors
                    )

            except Exception as exc:
                errors.append(f"Failed to store {result.file_path}: {exc}")
                logger.error(f"Neo4j write error for {result.file_path}: {exc}")

            # Emit progress every 10 files
            if i % 10 == 0 or i == total_files - 1:
                pct = 15 + int((i / total_files) * 35)
                emit(pct, 100, f"Stored {i + 1}/{total_files} files to graph...")

        # ── Step 3: Create edges (after all nodes exist) ──────────
        emit(52, 100, "Building CALLS and INHERITS relationships...")
        try:
            self.neo4j.create_calls_edges(parse_results)
            self.neo4j.create_inherits_edges(parse_results)
        except Exception as exc:
            errors.append(f"Edge creation error: {exc}")
            logger.error(f"Edge creation failed: {exc}")

        # ── Step 4: Embed and store in Qdrant ─────────────────────
        emit(60, 100, "Generating semantic embeddings (may take a moment)...")

        all_functions = [f for r in parse_results for f in r.functions]
        all_classes = [c for r in parse_results for c in r.classes]

        for i in range(0, len(all_functions), EMBED_BATCH_SIZE):
            chunk = all_functions[i : i + EMBED_BATCH_SIZE]
            try:
                self.qdrant.upsert_functions(chunk)
            except Exception as exc:
                errors.append(f"Embedding error (functions batch {i}): {exc}")
                logger.error(exc)

            pct = 60 + int((i / max(len(all_functions), 1)) * 30)
            emit(
                pct, 100,
                f"Embedded {min(i + EMBED_BATCH_SIZE, len(all_functions))}"
                f"/{len(all_functions)} functions...",
            )

        for i in range(0, len(all_classes), EMBED_BATCH_SIZE):
            chunk = all_classes[i : i + EMBED_BATCH_SIZE]
            try:
                self.qdrant.upsert_classes(chunk)
            except Exception as exc:
                errors.append(f"Embedding error (classes batch {i}): {exc}")

        elapsed = round(time.time() - start, 2)
        emit(100, 100, f"Done! Indexed {total_functions} functions in {elapsed}s")

        summary = IngestionSummary(
            repo_path=repo_path,
            files_parsed=total_files,
            functions_found=total_functions,
            classes_found=total_classes,
            imports_found=total_imports,
            elapsed_seconds=elapsed,
            status="success" if not errors else "partial",
            errors=errors[:20],   # Cap error list length
        )
        logger.info(f"Ingestion complete: {summary.model_dump()}")
        return summary

    def ingest_file(self, file_path: str) -> dict:
        """
        Ingest a single file incrementally.
        Used in Phase 4 for file-watcher based updates (re-ingest
        only the changed file rather than the entire repo).
        """
        result = parse_file(file_path)
        if result is None:
            return {"status": "skipped", "reason": "unsupported file type"}

        self.neo4j.create_file_node(result.file_path, result.language)

        for func in result.functions:
            self.neo4j.upsert_function(func)
        for cls in result.classes:
            self.neo4j.upsert_class(cls)

        self.qdrant.upsert_functions(result.functions)
        self.qdrant.upsert_classes(result.classes)

        return {
            "status": "success",
            "file_path": file_path,
            "functions": len(result.functions),
            "classes": len(result.classes),
        }
