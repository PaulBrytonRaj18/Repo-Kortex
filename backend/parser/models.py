"""
Data models for all parsed code entities.

These Pydantic models are the single source of truth that flows
through the entire pipeline:

  Tree-sitter walker → FunctionNode / ClassNode / ImportNode
       ↓
  Neo4j writer (graph/neo4j_client.py)
  Qdrant writer (vector/qdrant_client.py)
       ↓
  Phase 3: LlamaIndex retriever reads these from DBs
  Phase 4: FastAPI serializes them as JSON responses
  Phase 5: Frontend renders them in the graph panel

Never change field names here without updating the DB writers.
"""

from typing import Optional
from pydantic import BaseModel, Field


class FunctionNode(BaseModel):
    """Represents a single function or method extracted from source code."""

    # Unique ID format: "absolute/file/path.py:FunctionName:line_start"
    # This format lets Phase 3 reconstruct citations directly from the ID.
    id: str

    name: str
    file_path: str          # Absolute path to the source file
    line_start: int
    line_end: int
    params: list[str] = Field(default_factory=list)
    docstring: Optional[str] = None
    calls: list[str] = Field(default_factory=list)   # Names of functions called inside
    language: str = "python"
    class_name: Optional[str] = None    # Set if this is a method inside a class


class ClassNode(BaseModel):
    """Represents a class definition extracted from source code."""

    id: str                              # "absolute/file/path.py:ClassName:line_start"
    name: str
    file_path: str
    line_start: int
    line_end: int
    methods: list[str] = Field(default_factory=list)   # Method names (populated after walking)
    bases: list[str] = Field(default_factory=list)     # Parent class names
    docstring: Optional[str] = None
    language: str = "python"


class ImportNode(BaseModel):
    """Represents an import statement (used to build IMPORTS edges in Neo4j)."""

    file_path: str
    module: str             # The module being imported from
    names: list[str] = Field(default_factory=list)   # Specific names imported


class ParseResult(BaseModel):
    """
    Full result of parsing a single source file.
    This is what ast_walker.parse_file() returns,
    and what ingestion.py consumes.
    """

    file_path: str
    language: str
    functions: list[FunctionNode] = Field(default_factory=list)
    classes: list[ClassNode] = Field(default_factory=list)
    imports: list[ImportNode] = Field(default_factory=list)
    parse_errors: list[str] = Field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        return not self.functions and not self.classes

    @property
    def summary(self) -> str:
        return (
            f"{self.file_path}: "
            f"{len(self.functions)} functions, "
            f"{len(self.classes)} classes, "
            f"{len(self.imports)} imports"
        )


class IngestionSummary(BaseModel):
    """
    Returned by IngestionPipeline.ingest_repository().
    Phase 4 will serialize this as a JSON API response.
    """

    repo_path: str
    files_parsed: int
    functions_found: int
    classes_found: int
    imports_found: int
    elapsed_seconds: float
    status: str = "success"
    errors: list[str] = Field(default_factory=list)
