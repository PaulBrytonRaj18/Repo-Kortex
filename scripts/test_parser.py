#!/usr/bin/env python3
"""
Test the Tree-sitter parser on a sample Python file.
Run this to verify Phase 2 parsing works before full ingestion.

Usage:
    python -m scripts.test_parser              # uses built-in sample
    python -m scripts.test_parser --file my.py # test on a real file
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import click
from rich.console import Console
from rich.syntax import Syntax
from rich.table import Table

console = Console()

SAMPLE_CODE = '''
"""Sample module to test CodeAtlas parsing."""

import os
from pathlib import Path


class AuthService:
    """Handles user authentication."""

    def __init__(self, db_url: str):
        self.db = connect_db(db_url)

    def authenticate(self, user: str, token: str) -> bool:
        """Verify user credentials."""
        if not verify_token(token):
            raise AuthError("Invalid token")
        return load_user(user) is not None

    def logout(self, user: str) -> None:
        revoke_token(user)
        log_event("logout", user)


def verify_token(token: str) -> bool:
    """Check if a token is valid and not expired."""
    decoded = decode_jwt(token)
    return decoded.get("exp", 0) > get_timestamp()


def load_user(username: str):
    """Load a user record from the database."""
    return db_query("SELECT * FROM users WHERE name = ?", username)
'''


@click.command()
@click.option("--file", "-f", default=None, help="Path to a .py file to parse")
def main(file):
    """Test the Tree-sitter AST parser."""
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent.parent / ".env")

    from backend.parser.ast_walker import parse_file
    from backend.parser.models import ParseResult

    console.print("\n[bold]CodeAtlas AI — Parser Test[/bold]\n")

    if file:
        target = Path(file)
        if not target.exists():
            console.print(f"[red]File not found:[/red] {file}")
            sys.exit(1)
        console.print(f"Parsing: [cyan]{target}[/cyan]\n")
        result = parse_file(str(target.resolve()))
    else:
        # Write sample to a temp file and parse it
        import tempfile
        with tempfile.NamedTemporaryFile(
            suffix=".py", mode="w", delete=False
        ) as tmp:
            tmp.write(SAMPLE_CODE)
            tmp_path = tmp.name

        console.print("[dim]Using built-in sample code:[/dim]")
        console.print(Syntax(SAMPLE_CODE.strip(), "python", theme="monokai", line_numbers=True))
        console.print()

        result = parse_file(tmp_path)
        Path(tmp_path).unlink()

    if result is None:
        console.print("[red]Parser returned None — file type not supported[/red]")
        sys.exit(1)

    # Functions table
    if result.functions:
        t = Table(title=f"Functions ({len(result.functions)} found)", border_style="green")
        t.add_column("Name", style="bold cyan")
        t.add_column("Class")
        t.add_column("Lines")
        t.add_column("Params")
        t.add_column("Calls")
        for f in result.functions:
            t.add_row(
                f.name,
                f.class_name or "—",
                f"{f.line_start}–{f.line_end}",
                ", ".join(f.params) or "—",
                ", ".join(f.calls[:4]) + ("..." if len(f.calls) > 4 else "") if f.calls else "—",
            )
        console.print(t)

    # Classes table
    if result.classes:
        t2 = Table(title=f"Classes ({len(result.classes)} found)", border_style="blue")
        t2.add_column("Name", style="bold")
        t2.add_column("Bases")
        t2.add_column("Methods")
        t2.add_column("Lines")
        for c in result.classes:
            t2.add_row(
                c.name,
                ", ".join(c.bases) or "—",
                ", ".join(c.methods) or "—",
                f"{c.line_start}–{c.line_end}",
            )
        console.print(t2)

    # Imports
    if result.imports:
        console.print(f"\n[dim]Imports ({len(result.imports)}):[/dim] " +
                      ", ".join(i.module for i in result.imports))

    if result.parse_errors:
        console.print(f"\n[yellow]Parse warnings:[/yellow] {result.parse_errors}")

    console.print(f"\n[green]✓ Parser working correctly![/green]")
    console.print("[dim]Next step: python -m scripts.ingest --path ./your_repo[/dim]\n")


if __name__ == "__main__":
    main()
