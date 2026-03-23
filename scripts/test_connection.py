#!/usr/bin/env python3
"""
Quick connectivity test for all external services.

Run this FIRST after setting up your .env file to make sure
everything is connected before running ingestion.

Usage:
    python -m scripts.test_connection
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent / ".env")

from rich.console import Console
from rich.table import Table

console = Console()

def run():
    console.print("\n[bold]CodeAtlas AI — Connection Test[/bold]\n")
    results = []

    # 1. Neo4j
    try:
        from backend.graph.neo4j_client import Neo4jClient
        client = Neo4jClient()
        ok = client.verify_connection()
        results.append(("Neo4j", "✓ Connected" if ok else "✗ Unreachable",
                         "green" if ok else "red",
                         "bolt://localhost:7687" if ok else "Run: docker-compose up -d"))
    except Exception as e:
        results.append(("Neo4j", "✗ Error", "red", str(e)))

    # 2. Qdrant
    try:
        from backend.vector.qdrant_client import QdrantClient
        client = QdrantClient()
        ok = client.verify_connection()
        results.append(("Qdrant", "✓ Connected" if ok else "✗ Unreachable",
                         "green" if ok else "red",
                         "http://localhost:6333" if ok else "Run: docker-compose up -d"))
    except Exception as e:
        results.append(("Qdrant", "✗ Error", "red", str(e)))

    # 3. Anthropic
    try:
        from backend.core.anthropic_client import test_connection
        result = test_connection()
        ok = result["status"] == "ok"
        results.append(("Anthropic API", "✓ Connected" if ok else "✗ Failed",
                         "green" if ok else "red",
                         result.get("model", result.get("reason", ""))))
    except Exception as e:
        results.append(("Anthropic API", "✗ Error", "red", str(e)))

    # 4. Embedding model
    try:
        from backend.vector.embedder import embed_text
        vec = embed_text("test")
        ok = len(vec) > 0
        results.append(("Embedding model", "✓ Loaded" if ok else "✗ Failed",
                         "green" if ok else "red",
                         f"dim={len(vec)}"))
    except Exception as e:
        results.append(("Embedding model", "✗ Error", "red", str(e)[:60]))

    table = Table(border_style="dim")
    table.add_column("Service", style="bold", width=18)
    table.add_column("Status", width=18)
    table.add_column("Detail")

    for name, status, color, detail in results:
        table.add_row(name, f"[{color}]{status}[/{color}]", f"[dim]{detail}[/dim]")

    console.print(table)

    all_ok = all(r[3] != "red" or "✓" in r[1] for r in results)
    if all(r[2] == "green" for r in results):
        console.print("\n[green bold]All systems go! Ready to ingest.[/green bold]")
        console.print("Run: [cyan]python -m scripts.ingest --path ./your_repo[/cyan]\n")
    else:
        console.print("\n[yellow]Some services are not connected.[/yellow]")
        console.print("Start databases: [cyan]docker-compose up -d[/cyan]\n")

if __name__ == "__main__":
    run()
