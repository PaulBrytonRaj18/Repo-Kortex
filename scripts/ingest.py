#!/usr/bin/env python3
"""
CLI ingestion tool for CodeAtlas AI.

Usage (from codeatlas/ root):
    python -m scripts.ingest --path ./my_repo
    python -m scripts.ingest --path ./my_repo --clear
    python -m scripts.ingest --stats-only
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import click
from rich.console import Console
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn
from rich.table import Table

console = Console()


@click.command()
@click.option("--path", "-p", default=None, help="Path to the repository to ingest")
@click.option("--clear", is_flag=True, help="Clear existing data for this repo first")
@click.option("--stats-only", is_flag=True, help="Print DB stats and exit")
def main(path, clear, stats_only):
    """Ingest a code repository into CodeAtlas AI."""
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent.parent / ".env")

    from backend.graph.neo4j_client import Neo4jClient
    from backend.vector.qdrant_client import QdrantClient

    if stats_only:
        _print_stats()
        return

    if not path:
        console.print("[red]Error:[/red] --path is required when not using --stats-only")
        sys.exit(1)

    repo_path = Path(path).resolve()
    if not repo_path.exists():
        console.print(f"[red]Error:[/red] Path does not exist: {repo_path}")
        sys.exit(1)

    console.print(Panel(
        f"[bold]CodeAtlas AI[/bold] — Ingestion Pipeline\n"
        f"Repository: [cyan]{repo_path}[/cyan]\n"
        f"Clear existing: [yellow]{clear}[/yellow]",
        border_style="blue",
    ))

    console.print("\n[dim]Checking database connections...[/dim]")
    neo4j = Neo4jClient()
    qdrant = QdrantClient()

    if not neo4j.verify_connection():
        console.print("[red]✗ Neo4j unreachable.[/red] Run: docker-compose up -d")
        sys.exit(1)
    console.print("[green]✓[/green] Neo4j connected")

    if not qdrant.verify_connection():
        console.print("[red]✗ Qdrant unreachable.[/red] Run: docker-compose up -d")
        sys.exit(1)
    console.print("[green]✓[/green] Qdrant connected\n")

    from backend.parser.ingestion import IngestionPipeline
    pipeline = IngestionPipeline()
    pipeline.setup()

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        console=console,
    ) as progress:
        task = progress.add_task("Ingesting...", total=100)

        def on_progress(current: int, total: int, message: str):
            progress.update(task, completed=current, description=message[:65])

        start = time.time()
        summary = pipeline.ingest_repository(
            repo_path=str(repo_path),
            clear_existing=clear,
            progress_callback=on_progress,
        )

    table = Table(title="Ingestion Summary", border_style="green")
    table.add_column("Metric", style="dim")
    table.add_column("Value", style="bold")
    table.add_row("Status",          f"[green]{summary.status}[/green]")
    table.add_row("Files parsed",    str(summary.files_parsed))
    table.add_row("Functions found", str(summary.functions_found))
    table.add_row("Classes found",   str(summary.classes_found))
    table.add_row("Time elapsed",    f"{summary.elapsed_seconds:.2f}s")
    console.print(table)

    if summary.errors:
        console.print(f"\n[yellow]Warnings ({len(summary.errors)}):[/yellow]")
        for err in summary.errors[:5]:
            console.print(f"  [dim]{err}[/dim]")

    console.print(f"\n[green]✓ Done![/green] Indexed [bold]{summary.functions_found}[/bold] "
                  f"functions from [bold]{summary.files_parsed}[/bold] files")
    console.print("[dim]Neo4j Browser → http://localhost:7474[/dim]")
    console.print("[dim]Qdrant UI     → http://localhost:6333/dashboard[/dim]")


def _print_stats():
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent.parent / ".env")
    from backend.graph.neo4j_client import Neo4jClient
    from backend.vector.qdrant_client import QdrantClient

    neo4j = Neo4jClient()
    qdrant = QdrantClient()
    table = Table(title="CodeAtlas DB Stats", border_style="blue")
    table.add_column("Database", style="bold")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    g = neo4j.get_stats()
    table.add_row("Neo4j", "Functions",   str(g.get("functions", 0)))
    table.add_row("",      "Classes",     str(g.get("classes", 0)))
    table.add_row("",      "Files",       str(g.get("files", 0)))
    table.add_row("",      "CALLS edges", str(g.get("calls_edges", 0)))
    v = qdrant.get_stats()
    table.add_row("Qdrant", "Vectors",    str(v.get("total_vectors", 0)))
    table.add_row("",       "Collection", v.get("collection", "—"))
    console.print(table)


if __name__ == "__main__":
    main()
