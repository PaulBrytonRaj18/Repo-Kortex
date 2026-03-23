"""
Tree-sitter AST Walker.

Reads source files → parses them into ASTs → extracts structured
entities (functions, classes, imports, call relationships).

Currently supports: Python
Extend by adding a _walk_<language>() function and registering
it in LANGUAGE_WALKERS at the bottom of this file.

Phase 3+ note: The `calls` list on FunctionNode feeds the Neo4j
CALLS edge creation, which is what makes blast-radius analysis work.
Keep it accurate.
"""

from __future__ import annotations

import logging
from pathlib import Path

from tree_sitter_languages import get_parser as _get_ts_parser

from .models import ClassNode, FunctionNode, ImportNode, ParseResult

logger = logging.getLogger(__name__)

# ── Supported file extensions ──────────────────────────────────────
EXTENSION_TO_LANGUAGE: dict[str, str] = {
    ".py": "python",
    # Phase 2+: uncomment as you add walkers
    # ".js":  "javascript",
    # ".ts":  "typescript",
    # ".jsx": "javascript",
    # ".tsx": "typescript",
    # ".go":  "go",
    # ".rb":  "ruby",
    # ".rs":  "rust",
}

# Directories to always skip during repo walk
SKIP_DIRS: frozenset[str] = frozenset({
    ".git", "__pycache__", "node_modules", ".venv", "venv",
    "env", "dist", "build", ".pytest_cache", ".mypy_cache",
    "migrations", ".tox", "eggs", ".eggs",
})


# ══════════════════════════════════════════════════════════════════
#  Internal helpers
# ══════════════════════════════════════════════════════════════════

def _text(node, source: bytes) -> str:
    """Extract the raw text of a Tree-sitter node from the source bytes."""
    return source[node.start_byte:node.end_byte].decode("utf-8", errors="replace")


def _get_docstring(body_node, source: bytes) -> str | None:
    """
    Extract the first string literal from a function/class body —
    this is Python's docstring convention.
    """
    if body_node is None:
        return None
    for child in body_node.children:
        if child.type == "expression_statement":
            for inner in child.children:
                if inner.type == "string":
                    raw = _text(inner, source)
                    # Strip surrounding quotes and whitespace
                    return raw.strip("\"' \n\t").strip('"""').strip("'''").strip()
    return None


def _extract_calls(node, source: bytes) -> list[str]:
    """
    Recursively collect every function/method name that is called
    anywhere inside `node`. Used to build CALLS edges in Neo4j.

    We capture:
      - Direct calls:   verify(token)       → "verify"
      - Method calls:   self.db.connect()   → "connect"
    """
    results: list[str] = []

    if node.type == "call":
        func_node = node.child_by_field_name("function")
        if func_node:
            if func_node.type == "identifier":
                results.append(_text(func_node, source))
            elif func_node.type == "attribute":
                attr = func_node.child_by_field_name("attribute")
                if attr:
                    results.append(_text(attr, source))

    for child in node.children:
        results.extend(_extract_calls(child, source))

    return results


def _extract_params(func_node, source: bytes) -> list[str]:
    """Extract parameter names from a function_definition node."""
    params: list[str] = []
    params_node = func_node.child_by_field_name("parameters")
    if params_node is None:
        return params

    for child in params_node.children:
        match child.type:
            case "identifier":
                name = _text(child, source)
                if name not in ("self", "cls"):   # Skip implicit params
                    params.append(name)
            case "default_parameter" | "typed_parameter" | "typed_default_parameter":
                name_node = child.child_by_field_name("name")
                if name_node:
                    name = _text(name_node, source)
                    if name not in ("self", "cls"):
                        params.append(name)

    return params


def _make_function_id(file_path: str, name: str, line_start: int) -> str:
    """
    Deterministic unique ID for a function node.
    Format: "path/to/file.py:FunctionName:42"

    Phase 3 uses this ID to link Qdrant results back to Neo4j nodes.
    Phase 5 uses this ID in the graph visualization.
    """
    return f"{file_path}:{name}:{line_start}"


def _make_class_id(file_path: str, name: str, line_start: int) -> str:
    return f"{file_path}:{name}:{line_start}"


# ══════════════════════════════════════════════════════════════════
#  Python Walker
# ══════════════════════════════════════════════════════════════════

def _walk_python(tree, source: bytes, file_path: str) -> ParseResult:
    """
    Walk a Python AST and extract all functions, classes, and imports.
    Handles nested functions and class methods correctly.
    """
    functions: list[FunctionNode] = []
    classes: list[ClassNode] = []
    imports: list[ImportNode] = []

    def walk(node, current_class: str | None = None) -> None:
        # ── Function definition ────────────────────────────────────
        if node.type == "function_definition":
            name_node = node.child_by_field_name("name")
            if name_node:
                name = _text(name_node, source)
                line_start = node.start_point[0] + 1   # Tree-sitter is 0-indexed
                line_end = node.end_point[0] + 1
                body = node.child_by_field_name("body")

                func = FunctionNode(
                    id=_make_function_id(file_path, name, line_start),
                    name=name,
                    file_path=file_path,
                    line_start=line_start,
                    line_end=line_end,
                    params=_extract_params(node, source),
                    docstring=_get_docstring(body, source),
                    calls=list(set(_extract_calls(node, source))),
                    language="python",
                    class_name=current_class,
                )
                functions.append(func)

                # Walk into the function body — keeps current_class
                # so nested functions know their containing class.
                if body:
                    for child in body.children:
                        walk(child, current_class)
            return   # Don't fall through to generic walk below

        # ── Class definition ───────────────────────────────────────
        elif node.type == "class_definition":
            name_node = node.child_by_field_name("name")
            if name_node:
                class_name = _text(name_node, source)
                line_start = node.start_point[0] + 1
                line_end = node.end_point[0] + 1

                # Collect base class names
                bases: list[str] = []
                superclasses = node.child_by_field_name("superclasses")
                if superclasses:
                    for child in superclasses.children:
                        if child.type == "identifier":
                            bases.append(_text(child, source))
                        elif child.type == "attribute":
                            bases.append(_text(child, source))

                body = node.child_by_field_name("body")
                cls = ClassNode(
                    id=_make_class_id(file_path, class_name, line_start),
                    name=class_name,
                    file_path=file_path,
                    line_start=line_start,
                    line_end=line_end,
                    methods=[],   # Populated after walking the body
                    bases=bases,
                    docstring=_get_docstring(body, source),
                    language="python",
                )
                classes.append(cls)

                # Walk inside the class body, passing class_name down
                # so methods know which class they belong to.
                if body:
                    for child in body.children:
                        walk(child, class_name)
            return

        # ── import statement: `import os` or `import os, sys` ─────
        elif node.type == "import_statement":
            names: list[str] = []
            for child in node.children:
                if child.type == "dotted_name":
                    names.append(_text(child, source))
                elif child.type == "aliased_import":
                    name_part = child.child_by_field_name("name")
                    if name_part:
                        names.append(_text(name_part, source))
            if names:
                imports.append(ImportNode(
                    file_path=file_path,
                    module=names[0],
                    names=names,
                ))

        # ── from X import Y ────────────────────────────────────────
        elif node.type == "import_from_statement":
            module = ""
            imported_names: list[str] = []
            for child in node.children:
                if child.type == "dotted_name" and not module:
                    module = _text(child, source)
                elif child.type == "import_from_statement":
                    pass
                elif child.type == "identifier" and module:
                    imported_names.append(_text(child, source))
                elif child.type == "aliased_import":
                    name_part = child.child_by_field_name("name")
                    if name_part:
                        imported_names.append(_text(name_part, source))
            if module:
                imports.append(ImportNode(
                    file_path=file_path,
                    module=module,
                    names=imported_names,
                ))

        # ── Generic: walk all children ─────────────────────────────
        for child in node.children:
            walk(child, current_class)

    walk(tree.root_node)

    # Back-fill class.methods from the functions we collected
    class_index = {c.name: c for c in classes}
    for func in functions:
        if func.class_name and func.class_name in class_index:
            class_index[func.class_name].methods.append(func.name)

    parse_errors: list[str] = []
    if tree.root_node.has_error:
        parse_errors.append("Tree-sitter detected syntax errors — some nodes may be incomplete")

    return ParseResult(
        file_path=file_path,
        language="python",
        functions=functions,
        classes=classes,
        imports=imports,
        parse_errors=parse_errors,
    )


# ══════════════════════════════════════════════════════════════════
#  Public API
# ══════════════════════════════════════════════════════════════════

# Map language name → walker function.
# Add new languages here as you implement their walkers.
LANGUAGE_WALKERS = {
    "python": _walk_python,
    # "javascript": _walk_javascript,   # Phase 2+
}


def parse_file(file_path: str) -> ParseResult | None:
    """
    Parse a single source file and return a ParseResult.
    Returns None if the file extension is not supported.

    This is the atomic unit used by:
      - parse_repository() below (bulk ingestion)
      - IngestionPipeline.ingest_file() (incremental updates in Phase 4)
    """
    path = Path(file_path)
    suffix = path.suffix.lower()

    language = EXTENSION_TO_LANGUAGE.get(suffix)
    if language is None:
        return None

    walker = LANGUAGE_WALKERS.get(language)
    if walker is None:
        logger.warning(f"No walker for language '{language}' (file: {file_path})")
        return None

    try:
        source = path.read_bytes()
        parser = _get_ts_parser(language)
        tree = parser.parse(source)
        return walker(tree, source, str(path.resolve()))

    except Exception as exc:
        logger.error(f"Failed to parse {file_path}: {exc}")
        return ParseResult(
            file_path=str(path.resolve()),
            language=language,
            parse_errors=[str(exc)],
        )


def parse_repository(
    repo_path: str,
    extensions: list[str] | None = None,
) -> list[ParseResult]:
    """
    Walk an entire repository and parse every supported source file.
    Returns a list of ParseResult — one per file.

    Args:
        repo_path:  Path to the repository root.
        extensions: Limit to specific extensions, e.g. [".py"].
                    Defaults to all supported extensions.

    Used by:
      - scripts/ingest.py (Phase 1/2 CLI)
      - IngestionPipeline.ingest_repository() (Phase 4 API)
    """
    if extensions is None:
        extensions = list(EXTENSION_TO_LANGUAGE.keys())

    root = Path(repo_path).resolve()
    results: list[ParseResult] = []

    for file_path in sorted(root.rglob("*")):
        # Skip non-source-directory paths
        if any(part in SKIP_DIRS for part in file_path.parts):
            continue
        if file_path.suffix.lower() not in extensions:
            continue
        if not file_path.is_file():
            continue

        result = parse_file(str(file_path))
        if result is not None:
            results.append(result)
            logger.debug(result.summary)

    logger.info(
        f"Parsed {len(results)} files in {repo_path} "
        f"({sum(len(r.functions) for r in results)} functions, "
        f"{sum(len(r.classes) for r in results)} classes)"
    )
    return results
