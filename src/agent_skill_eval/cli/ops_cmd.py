"""Operational CLI commands: doctor and cleanup."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

import typer
from rich.markup import escape as markup_escape
from rich.table import Table

from agent_skill_eval.cli.app import app, console
from agent_skill_eval.cli.common import (
    AGENT_CHOICES,
    _cleanup_manifest,
    _grader_settings,
    _is_safe_cleanup_workspace,
    _load_manifest,
    _missing_grader_credentials_message,
    _parse_agent_type_options,
    _resolve_cli_profile,
)
from agent_skill_eval.git_state import repo_provider
from agent_skill_eval.graders import GRADER_API_RESPONSES, LLMGrader
from agent_skill_eval.harnesses import HARNESSES, get_cli_version, strip_terminal_escapes
from agent_skill_eval.models import SIDE_EFFECT_LEVELS, AgentType
from agent_skill_eval.reports import _iteration_suffix
from agent_skill_eval.skills import SkillInstaller
from agent_skill_eval.validation import EvalSuiteValidationError, EvalSuiteValidationReport, load_and_validate_suite


def _auth_probe_command(agent_type: AgentType) -> Optional[list[str]]:
    return {
        AgentType.OPENCODE: ["opencode", "auth", "list"],
        AgentType.CLAUDE_CODE: ["claude", "auth", "status"],
        AgentType.CODEX: ["codex", "login", "status"],
    }.get(agent_type)


def _run_auth_probe(probe: list[str]) -> tuple[str, str]:
    try:
        result = subprocess.run(
            probe,
            capture_output=True,
            stdin=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
        )
    except (subprocess.SubprocessError, OSError) as e:
        return "warn", f"could not probe auth via {' '.join(probe)} ({type(e).__name__}); verify login manually"
    first = (result.stdout or result.stderr or "").strip().splitlines()
    # CLI output is untrusted here: strip escapes/markup before it reaches
    # the Rich table (and keep it to one short line).
    detail = markup_escape(strip_terminal_escapes(first[0].strip()))[:120] if first else ""
    if result.returncode == 0:
        return "ok", f"auth probe passed: {detail or 'no output'}"
    return "warn", f"auth probe failed ({detail or 'non-zero exit'}); first run may fail authentication"


def _sensitive_env_names() -> list[str]:
    """Names (never values) of credential-like env vars present in this process."""
    pattern = re.compile(r"(_API_KEY|_TOKEN|SECRET|PASSWORD|RESPONSES_API_|AGENTIC_CHAT_)", re.IGNORECASE)
    return sorted(name for name in os.environ if pattern.search(name) and os.environ.get(name))


@app.command()
def doctor(
    skill: Optional[Path] = typer.Option(None, "--skill", "-s", help="Optional skill directory to check"),
    evals: Optional[Path] = typer.Option(None, "--evals", "-e", help="Optional evals.json file to validate"),
    agents: list[str] = typer.Option(
        ["opencode"],
        "--agent",
        "-a",
        help=f"Agent CLI(s) to check: {AGENT_CHOICES}",
    ),
    eval_ids: list[str] = typer.Option(
        [],
        "--eval-id",
        help="Only validate the eval case with this id. Repeatable.",
    ),
    side_effect_levels: list[str] = typer.Option(
        [],
        "--side-effect-level",
        help=(
            "Only validate eval cases with this side-effect level. "
            f"Repeatable. Choices: {', '.join(SIDE_EFFECT_LEVELS)}"
        ),
    ),
    source_repo: Optional[str] = typer.Option(
        None,
        "--source-repo",
        help="Source repo URL planned for a run; checks gh for GitHub or glab for GitLab",
    ),
    grader_model: Optional[str] = typer.Option(
        None,
        "--grader-model",
        help="LLM grader model planned for a run; pass '' to disable LLM-grader credential checks",
    ),
    grader_base_url: Optional[str] = typer.Option(None, "--grader-base-url", help="Custom API base URL for grader"),
    grader_api: Optional[str] = typer.Option(
        None,
        "--grader-api",
        help="Grader API shape: chat-completions or responses (auto-detected; see README)",
    ),
    grader_key_file: Optional[Path] = typer.Option(
        None,
        "--grader-key-file",
        help="Read the LLM grader API key from this file instead of environment variables",
    ),
    profile: Optional[str] = typer.Option(
        None,
        "--profile",
        "-P",
        help="Named profile from ase.toml / ~/.config/agent-skill-eval/config.toml, or built-in 'opencode'",
    ),
):
    """Preflight local tools, skill metadata, eval files, and grader credentials."""

    failures = 0
    warnings = 0
    table = Table(title="agent-skill-eval doctor")
    table.add_column("Check", style="cyan")
    table.add_column("Status")
    table.add_column("Detail")

    def add_check(name: str, status: str, detail: str) -> None:
        nonlocal failures, warnings
        if status == "fail":
            failures += 1
            rendered = "[red]fail[/red]"
        elif status == "warn":
            warnings += 1
            rendered = "[yellow]warn[/yellow]"
        else:
            rendered = "[green]ok[/green]"
        table.add_row(name, rendered, detail)

    agent_types = _parse_agent_type_options(agents)
    for agent_type in agent_types:
        command = HARNESSES[agent_type].version_command
        if command is None:
            add_check(f"agent:{agent_type.value}", "ok", "built-in harness; no external CLI required")
            continue
        version = get_cli_version(agent_type)
        if version:
            add_check(f"agent:{agent_type.value}", "ok", markup_escape(version))
            # Best-effort auth probe (only when the binary runs): --version
            # proves it exists, not that the first paid call will
            # authenticate. Probe failures are warnings, never failures.
            probe = _auth_probe_command(agent_type)
            if probe is not None:
                probe_status, probe_detail = _run_auth_probe(probe)
                add_check(f"agent:{agent_type.value}:auth", probe_status, probe_detail)
        else:
            add_check(
                f"agent:{agent_type.value}",
                "fail",
                f"Could not run {' '.join(command)}; install/authenticate the CLI before running evals",
            )

    if skill is not None:
        try:
            installer = SkillInstaller(skill)
            problems = installer.frontmatter_problems()
            skill_warnings = installer.frontmatter_warnings()
            if problems:
                add_check("skill", "fail", "; ".join(problems))
            elif skill_warnings:
                add_check("skill", "warn", "; ".join(skill_warnings))
            else:
                add_check("skill", "ok", str(skill))
            counts = installer.audit_counts()
            if counts["external_links"]:
                add_check(
                    "skill:audit",
                    "warn",
                    f"{counts['external_links']} skill file(s) link outside the skill directory; "
                    "runs will refuse them unless --allow-external-skill-links is passed",
                )
            elif counts["symlinks"] or counts["executables"] or counts["binaries"]:
                add_check(
                    "skill:audit",
                    "ok",
                    f"symlinks={counts['symlinks']} executables={counts['executables']} binaries={counts['binaries']}",
                )
        except (FileNotFoundError, ValueError) as e:
            add_check("skill", "fail", str(e))
    else:
        add_check("skill", "warn", "No --skill supplied; skipped skill metadata checks")

    report: EvalSuiteValidationReport | None = None
    if evals is not None:
        try:
            _, report = load_and_validate_suite(evals, eval_ids=eval_ids, side_effect_levels=side_effect_levels)
            detail = f"{report.selected_eval_count} eval(s), {report.total_assertions} assertion(s)"
            add_check("evals", "ok", detail)
        except EvalSuiteValidationError as e:
            add_check("evals", "fail", str(e).replace("\n", "; "))
    else:
        add_check("evals", "warn", "No --evals supplied; skipped suite validation")

    credential_names = _sensitive_env_names()
    add_check(
        "env:credential-names",
        "ok",
        f"{len(credential_names)} credential-like variable(s) set: {', '.join(credential_names) or 'none'}"
        " (names only; values never shown)",
    )

    resolved_profile = _resolve_cli_profile(profile)
    if resolved_profile is not None:
        add_check("profile", "ok", f"active profile: {resolved_profile.name}")

    grader = _grader_settings(
        grader_model=grader_model,
        grader_base_url=grader_base_url,
        grader_key_file=grader_key_file,
        grader_api=grader_api,
        profile=resolved_profile,
    )
    grader_has_credentials = (
        LLMGrader.has_credentials(
            grader["key_file"],
            grader["api"],
            grader["base_url"],
            api_key=grader["api_key"],
            api_key_env=grader["api_key_env"],
        )
        if grader["model"]
        else False
    )
    if grader["model"] and report and report.llm_assertions and not grader_has_credentials:
        missing = _missing_grader_credentials_message(
            grader["key_file"], grader["api"], grader["base_url"], grader["api_key_env"]
        )
        add_check(
            "llm-grader",
            "fail",
            f"{len(report.llm_assertions)} assertion(s) need LLM grading, but {missing}",
        )
    elif grader["model"] and not grader_has_credentials:
        missing = _missing_grader_credentials_message(
            grader["key_file"], grader["api"], grader["base_url"], grader["api_key_env"]
        )
        add_check(
            "llm-grader",
            "warn",
            f"No grader API key available ({missing}); deterministic-only suites can still run",
        )
    elif grader["model"]:
        if grader["source"]:
            backend = f"OpenCode ({grader['source']})"
        elif grader["api"] == GRADER_API_RESPONSES:
            backend = "Responses API"
        else:
            backend = "OpenAI-compatible"
        add_check("llm-grader", "ok", f"{backend} credentials available for {grader['model']}")
    else:
        add_check("llm-grader", "ok", "disabled by --grader-model ''")

    source_provider = repo_provider(source_repo)
    needs_glab = bool(source_repo and source_provider == "gitlab")
    needs_gh = bool(source_repo and source_provider != "gitlab")
    if report:
        needs_gh = needs_gh or (
            source_provider != "gitlab"
            and any(item.method == "pr-created" for item in report.assertion_classifications)
        )
    if needs_gh:
        gh = shutil.which("gh")
        add_check("gh", "ok" if gh else "fail", gh or "gh CLI not found on PATH")
    else:
        add_check("gh", "ok", "not required by supplied options/evals")
    if needs_glab:
        glab = shutil.which("glab")
        add_check("glab", "ok" if glab else "fail", glab or "glab CLI not found on PATH")
    else:
        add_check("glab", "ok", "not required by supplied options")

    console.print(table)
    if failures:
        console.print(f"[red]Doctor found {failures} failure(s) and {warnings} warning(s).[/red]")
        raise typer.Exit(1)
    if warnings:
        console.print(f"[yellow]Doctor found {warnings} warning(s).[/yellow]")
    else:
        console.print("[green]Doctor checks passed.[/green]")


@app.command()
def cleanup(
    iteration: Optional[Path] = typer.Option(
        None,
        "--iteration",
        "-i",
        help="Path to an iteration directory (e.g. eval-workspace/<skill>-workspace/iteration-1). "
        "If omitted, all iteration dirs under --workspace are cleaned up.",
    ),
    workspace: Path = typer.Option(
        Path.cwd() / "eval-workspace",
        "--workspace",
        "-w",
        help="Base directory for eval workspace (used when --iteration is omitted)",
    ),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation"),
):
    """Clean up eval artifacts from cleanup.json manifests.

    This command is SAFE: it only closes PRs/MRs and deletes branches that were
    recorded in ``cleanup.json`` by a previous ``run`` invocation. It will
    never close unrelated review requests or delete unrelated branches.
    """
    iteration_dirs: list[Path] = []
    if iteration:
        if not iteration.exists():
            console.print(f"[red]Iteration directory not found: {iteration}[/red]")
            raise typer.Exit(1)
        iteration_dirs = [iteration]
    else:
        if not workspace.exists():
            console.print(f"[yellow]Workspace directory not found: {workspace}[/yellow]")
            return
        iteration_dirs = sorted((p for p in workspace.glob("*/iteration-*") if p.is_dir()), key=_iteration_suffix)

    if not iteration_dirs:
        console.print("[yellow]No iteration directories found[/yellow]")
        return

    for iter_dir in iteration_dirs:
        manifest = _load_manifest(iter_dir)
        if manifest is None:
            console.print(f"[yellow]{iter_dir.name}: no cleanup.json, skipping source repo cleanup[/yellow]")
            continue

        has_remote = bool(manifest.remote_branches or manifest.pr_numbers or manifest.merge_request_numbers)
        has_workspaces = bool(manifest.workspaces)
        if not has_remote and not has_workspaces:
            continue

        if has_remote:
            review_count = len(manifest.merge_request_numbers or manifest.pr_numbers)
            project = manifest.source_repo_project or manifest.source_repo_slug
            console.print(
                f"[cyan]{iter_dir.name}: cleaning {len(manifest.remote_branches)} branch(es), "
                f"{review_count} review request(s) on {project}[/cyan]"
            )
        if has_workspaces:
            console.print(f"[cyan]{iter_dir.name}: removing {len(manifest.workspaces)} workspace(s)[/cyan]")

        if not yes:
            confirm = typer.confirm("Proceed?", default=False)
            if not confirm:
                console.print("  [dim]Skipped[/dim]")
                continue

        if has_remote:
            _cleanup_manifest(manifest, source_repo=manifest.source_repo)

        if has_workspaces:
            allowed_roots = (workspace, iter_dir.parent, iter_dir.parent.parent, Path(tempfile.gettempdir()))
            for ws_path in manifest.workspaces:
                ws = Path(ws_path)
                if _is_safe_cleanup_workspace(ws, allowed_roots):
                    shutil.rmtree(ws)
                elif ws.exists() or ws.is_symlink():
                    console.print(
                        f"  [yellow]Refusing to remove unsafe workspace path from cleanup.json: {ws}[/yellow]"
                    )

    console.print("[green]Cleanup complete![/green]")
