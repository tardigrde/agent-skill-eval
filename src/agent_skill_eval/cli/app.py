"""Root Typer application instance and global CLI options."""

from __future__ import annotations

from typing import Optional

import typer
from dotenv import load_dotenv
from rich.console import Console

from agent_skill_eval import __version__
from agent_skill_eval.infra.logging import configure_logging


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"agent-skill-eval {__version__}")
        raise typer.Exit()


app = typer.Typer(name="agent-skill-eval", help="Evaluate agent skills across OpenCode, Claude Code, Codex, and Fake")
console = Console()


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    version: Optional[bool] = typer.Option(
        None, "--version", "-v", callback=_version_callback, is_eager=True, help="Show version and exit"
    ),
    verbose: bool = typer.Option(False, "--verbose", help="Enable debug logging to stderr"),
    quiet: bool = typer.Option(False, "--quiet", "-q", help="Only log errors to stderr"),
) -> None:
    """Evaluate agent skills across OpenCode, Claude Code, Codex, and Fake."""
    load_dotenv()
    configure_logging(verbose=verbose, quiet=quiet)
    if ctx.invoked_subcommand is None:
        typer.echo(ctx.get_help())
        raise typer.Exit()
