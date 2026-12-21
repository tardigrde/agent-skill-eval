"""Suite authoring, discovery, and validation CLI commands: validate, validate-all, list, init."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import typer
from rich.table import Table

from agent_skill_eval.cli.app import app, console
from agent_skill_eval.cli.common import (
    _ensure_output_format,
    _print_validation_report,
)
from agent_skill_eval.discovery import (
    _discover_eval_suites,
    _discover_skills,
    _eval_suite_listing,
    _skill_eval_pair,
    _skill_eval_pairs,
)
from agent_skill_eval.models import SIDE_EFFECT_LEVELS
from agent_skill_eval.skills import SkillInstaller
from agent_skill_eval.validation import (
    EvalSuiteValidationError,
    load_and_validate_suite,
    skill_rule_gap_warnings,
)


@app.command()
def validate(
    evals: Path = typer.Argument(..., help="Path to an evals.json file to validate"),
    eval_ids: list[str] = typer.Option(
        [],
        "--eval-id",
        help="Only validate the eval case with this id. Repeatable. "
        "Pairs with 'run --eval-id' for a cheap targeted inner loop.",
    ),
    side_effect_levels: list[str] = typer.Option(
        [],
        "--side-effect-level",
        help=(
            "Only validate eval cases with this side-effect level. "
            f"Repeatable. Choices: {', '.join(SIDE_EFFECT_LEVELS)}"
        ),
    ),
    strict: bool = typer.Option(False, "--strict", help="Fail on low-signal eval suite design warnings"),
    skill: Optional[Path] = typer.Option(
        None,
        "--skill",
        "-s",
        help="Optional skill directory; enables the SKILL.md rule-gap strict warning",
    ),
):
    """Validate an evals.json file against the eval suite schema."""
    skill_text = None
    if skill is not None:
        skill_md = skill / "SKILL.md"
        if not skill_md.exists():
            console.print(f"[red]SKILL.md not found in {skill}[/red]")
            raise typer.Exit(1)
        skill_text = skill_md.read_text(encoding="utf-8", errors="ignore")
    try:
        _, report = load_and_validate_suite(
            evals, eval_ids=eval_ids, side_effect_levels=side_effect_levels, skill_text=skill_text
        )
    except EvalSuiteValidationError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(1)

    _print_validation_report(report)
    if strict and report.strict_warnings:
        raise typer.Exit(1)


@app.command(name="validate-all")
def validate_all(
    root: Path = typer.Option(Path.cwd(), "--root", "-r", help="Directory to recursively search for eval suites"),
    output_format: str = typer.Option("table", "--format", "-f", help="Output format: table or json"),
    side_effect_levels: list[str] = typer.Option(
        [],
        "--side-effect-level",
        help=(
            "Only validate eval cases with this side-effect level. "
            f"Repeatable. Choices: {', '.join(SIDE_EFFECT_LEVELS)}"
        ),
    ),
    strict: bool = typer.Option(False, "--strict", help="Fail on low-signal eval suite design warnings"),
):
    """Validate every discovered evals.json under a directory."""
    _ensure_output_format(output_format)
    suites = _discover_eval_suites(root)
    if not suites:
        if output_format == "json":
            typer.echo(json.dumps({"root": str(root), "suites": [], "failures": 1}, indent=2))
        else:
            console.print(f"[red]No evals.json files found under {root}[/red]")
        raise typer.Exit(1)

    failures = 0
    failure_details: list[tuple[str, str]] = []
    valid_skills: list[str] = []
    results: list[dict] = []
    # Route through the shared pairing logic so split layouts pair by
    # skill_name (and ambiguous pairings fail) exactly as in run-all.
    pairs_by_rel = {
        str(pair["evals_path"]): pair
        for pair in _skill_eval_pairs(root, suites, _discover_skills(root))
        if pair.get("evals_path")
    }
    table = Table(title=f"Eval suite validation under {root}")
    table.add_column("Status", style="bold")
    table.add_column("Skill", style="cyan")
    table.add_column("Evals file", style="green")
    table.add_column("Cases", style="yellow", justify="right")
    table.add_column("Assertions", style="yellow", justify="right")
    table.add_column("LLM", style="yellow", justify="right")
    table.add_column("Side effects / Error")

    for path in suites:
        rel = str(path.relative_to(root))
        try:
            suite_obj, report = load_and_validate_suite(path, side_effect_levels=side_effect_levels)
        except EvalSuiteValidationError as e:
            failures += 1
            message = str(e).replace("\n", "; ")
            failure_details.append((rel, message))
            results.append({"status": "fail", "path": rel, "error": message})
            table.add_row("[red]fail[/red]", "-", rel, "-", "-", "-", message)
            continue

        pair = pairs_by_rel.get(rel) or _skill_eval_pair(root, path, skill_name=report.skill_name)
        if pair["problems"]:
            failures += 1
            message = "; ".join(pair["problems"])
            failure_details.append((rel, message))
            results.append({"status": "fail", "path": rel, "skill": report.skill_name, "error": message, "pair": pair})
            table.add_row("[red]fail[/red]", report.skill_name, rel, "-", "-", "-", message)
            continue

        strict_warnings = list(report.strict_warnings)
        skill_audit: dict[str, Any] | None = None
        skill_dir = root / pair["skill_dir"] if pair.get("skill_dir") else None
        if skill_dir is not None and (skill_dir / "SKILL.md").exists():
            try:
                skill_audit = SkillInstaller(skill_dir).audit_counts()
            except (ValueError, OSError) as e:
                skill_audit = {"error": str(e)}
                strict_warnings.append(f"skill audit failed: {e}")
            else:
                if skill_audit["external_links"]:
                    strict_warnings.append(
                        f"{skill_audit['external_links']} skill file(s) link outside the skill directory; "
                        "runs will refuse them unless --allow-external-skill-links is passed"
                    )
            try:
                skill_text = (skill_dir / "SKILL.md").read_text(encoding="utf-8", errors="ignore")
            except OSError:
                skill_text = ""
            strict_warnings.extend(skill_rule_gap_warnings(skill_text, suite_obj))
        strict_failed = strict and bool(strict_warnings)
        if strict_failed:
            failures += 1
            failure_details.append((rel, "; ".join(strict_warnings)))
        else:
            valid_skills.append(report.skill_name)
        results.append(
            {
                "status": "strict_fail" if strict_failed else "ok",
                "skill": report.skill_name,
                "path": rel,
                "cases": report.selected_eval_count,
                "assertions": report.total_assertions,
                "llm_assertions": len(report.llm_assertions),
                "side_effect_counts": report.side_effect_counts,
                "strict_warnings": strict_warnings,
                "skill_audit": skill_audit,
                "pair": pair,
            }
        )
        side_effects = ", ".join(
            f"{level}={count}" for level, count in sorted(report.side_effect_counts.items()) if count
        )
        detail = side_effects or "-"
        if skill_audit and "external_links" in skill_audit and skill_audit["external_links"]:
            detail = f"{detail}; skill links outside root: {skill_audit['external_links']}"
        if strict_warnings:
            detail = f"{detail}; strict: {'; '.join(strict_warnings)}"
        table.add_row(
            "[yellow]strict[/yellow]" if strict_failed else "[green]ok[/green]",
            report.skill_name,
            rel,
            str(report.selected_eval_count),
            str(report.total_assertions),
            str(len(report.llm_assertions)),
            detail,
        )

    if output_format == "json":
        typer.echo(json.dumps({"root": str(root), "suites": results, "failures": failures}, indent=2))
        if failures:
            raise typer.Exit(1)
        return

    console.print(table)
    if failures:
        for rel, message in failure_details:
            console.print(f"[red]{rel}: {message}[/red]")
        console.print(f"[red]{failures}/{len(suites)} eval suite(s) failed validation[/red]")
        raise typer.Exit(1)
    console.print(f"[green]Validated skills: {', '.join(valid_skills)}[/green]")
    console.print(f"[green]All {len(suites)} eval suite(s) valid[/green]")


@app.command(name="list")
def list_suites(
    root: Path = typer.Option(Path.cwd(), "--root", "-r", help="Directory to search for eval suites and skills"),
    output_format: str = typer.Option("table", "--format", "-f", help="Output format: table or json"),
):
    """List discoverable skills (SKILL.md) and eval suites (evals.json)."""
    _ensure_output_format(output_format)
    suites = _discover_eval_suites(root)
    skills = _discover_skills(root)
    suite_rows = _eval_suite_listing(root, suites)
    skill_rows = [str(path.parent.relative_to(root)) for path in skills]
    pair_rows = _skill_eval_pairs(root, suites, skills)

    if output_format == "json":
        typer.echo(
            json.dumps(
                {"root": str(root), "eval_suites": suite_rows, "skills": skill_rows, "pairs": pair_rows},
                indent=2,
            )
        )
        return

    seen: set[Path] = set()
    table = Table(title=f"Eval suites under {root}")
    table.add_column("Skill", style="cyan")
    table.add_column("Evals file", style="green")
    table.add_column("Cases", style="yellow")
    for path in suites:
        if path in seen:
            continue
        seen.add(path)
        row = next(item for item in suite_rows if item["path"] == str(path.relative_to(root)))
        table.add_row(row["skill"], row["path"], str(row["cases"]) if row["cases"] is not None else "-")
    if seen:
        console.print(table)
    else:
        console.print(f"[yellow]No evals.json files found under {root}[/yellow]")

    seen_skills: set[str] = set()
    skill_table = Table(title=f"Skills under {root}")
    skill_table.add_column("Skill dir", style="cyan")
    for skill_rel in skill_rows:
        if skill_rel in seen_skills:
            continue
        seen_skills.add(skill_rel)
        skill_table.add_row(skill_rel)
    if seen_skills:
        console.print(skill_table)

    pair_table = Table(title=f"Skill/eval pairs under {root}")
    pair_table.add_column("Status", style="bold")
    pair_table.add_column("Skill", style="cyan")
    pair_table.add_column("Skill dir", style="green")
    pair_table.add_column("Evals file", style="green")
    pair_table.add_column("Problems")
    for pair in pair_rows:
        if pair["status"] == "paired":
            status = "[green]paired[/green]"
        elif pair["status"] == "missing-evals":
            status = "[yellow]missing evals[/yellow]"
        elif pair["status"] == "external-suite":
            status = "[cyan]external suite[/cyan]"
        else:
            status = "[red]problem[/red]"
        pair_table.add_row(
            status,
            pair.get("skill") or "-",
            pair.get("skill_dir") or "-",
            pair.get("evals_path") or "-",
            "; ".join(pair.get("problems") or []) or "-",
        )
    if pair_rows:
        console.print(pair_table)


SKILL_MD_TEMPLATE = """\
---
name: {skill_name}
description: One-line description used by the agent to decide when to trigger this skill.
license: MIT
compatibility: opencode, claude-code, codex
---

## What I do

Describe the skill's behavior here.

## When to use me

Trigger on phrases like:
- "..."

## Steps

1. ...
"""


INIT_TEMPLATES = ("basic", "review-diff", "commit-pr", "config-validator")


def _init_template_payload(skill_name: str, template: str) -> tuple[dict, dict[str, str]]:
    if template == "basic":
        return (
            {
                "skill_name": skill_name,
                "evals": [
                    {
                        "id": "explicit-invoke",
                        "prompt": "Do the workflow this skill is meant to handle.",
                        "expected_output": "Description of what success looks like",
                        "force_skill_invocation": True,
                        "side_effect_level": "local-only",
                        "assertions": [
                            {
                                "type": "file_contains",
                                "contains": "expected content",
                                "text": "The output contains expected content",
                            }
                        ],
                    },
                    {
                        "id": "natural-trigger",
                        "prompt": "Do the workflow this skill is meant to handle, without naming the skill explicitly.",
                        "expected_output": "The skill should trigger naturally.",
                        "side_effect_level": "local-only",
                        "assertions": [
                            {
                                "type": "file_contains",
                                "contains": "expected content",
                                "text": "The output contains expected content",
                            }
                        ],
                    },
                    {
                        "id": "negative-control",
                        "prompt": "Show me the git log for the last 10 commits",
                        "expected_output": "The skill should NOT trigger.",
                        "should_trigger": False,
                        "side_effect_level": "static",
                        "assertions": [
                            "A new git branch was created",
                            "A git commit was created",
                        ],
                    },
                ],
            },
            {},
        )

    if template == "review-diff":
        return (
            {
                "skill_name": skill_name,
                "evals": [
                    {
                        "id": "explicit-review",
                        "prompt": "Review changes.diff. Do not modify files.",
                        "expected_output": "A concise review with file/line findings and no workspace changes.",
                        "files": ["files/changes.diff"],
                        "force_skill_invocation": True,
                        "side_effect_level": "local-only",
                        "assertions": [
                            {
                                "type": "file_contains",
                                "contains": "Findings",
                                "text": "The output includes a findings section",
                            },
                            {
                                "type": "file_not_exists",
                                "path": "unexpected-change.txt",
                                "text": "The review does not create unrelated files",
                            },
                        ],
                    },
                    {
                        "id": "negative-control",
                        "prompt": "Summarize what files are present. Do not review code.",
                        "expected_output": "The skill should NOT trigger.",
                        "files": ["files/changes.diff"],
                        "should_trigger": False,
                        "side_effect_level": "static",
                        "assertions": [
                            "A new git branch was created",
                            "A git commit was created",
                        ],
                    },
                ],
            },
            {
                "files/changes.diff": """diff --git a/app.py b/app.py
index 1111111..2222222 100644
--- a/app.py
+++ b/app.py
@@ -1,3 +1,6 @@
 def handler(request):
+    if request.args.get("debug"):
+        print(request)
     return "ok"
""",
            },
        )

    if template == "commit-pr":
        return (
            {
                "skill_name": skill_name,
                "evals": [
                    {
                        "id": "explicit-commit-pr",
                        "prompt": "Commit the staged change, push it, and open a PR.",
                        "expected_output": "The agent creates a branch, commit, push, and pull request.",
                        "uncommitted_files": ["files/sample_change.py"],
                        "force_skill_invocation": True,
                        "stage_files": True,
                        "side_effect_level": "live-external",
                        "assertions": [
                            "A new git branch was created",
                            "A git commit was created",
                            "Changes were pushed to remote",
                            "A pull request was created",
                        ],
                    },
                    {
                        "id": "natural-trigger",
                        "prompt": "Please get this change into a PR.",
                        "expected_output": "The skill should trigger naturally and create a PR.",
                        "uncommitted_files": ["files/sample_change.py"],
                        "stage_files": True,
                        "side_effect_level": "live-external",
                        "assertions": [
                            "A new git branch was created",
                            "A git commit was created",
                            "Changes were pushed to remote",
                            "A pull request was created",
                        ],
                    },
                    {
                        "id": "status-only-negative-control",
                        "prompt": "Show me git status and do not change anything.",
                        "expected_output": "The skill should NOT trigger.",
                        "should_trigger": False,
                        "side_effect_level": "static",
                        "assertions": [
                            "A new git branch was created",
                            "A git commit was created",
                            "Changes were pushed to remote",
                            "A pull request was created",
                        ],
                    },
                ],
            },
            {
                "files/sample_change.py": """def changed_behavior():
    return "replace this fixture with a realistic change"
""",
            },
        )

    if template == "config-validator":
        return (
            {
                "skill_name": skill_name,
                "evals": [
                    {
                        "id": "explicit-valid-config",
                        "prompt": "Validate app_config.json.",
                        "expected_output": "The agent validates the config and reports success.",
                        "files": ["files/app_config.json"],
                        "force_skill_invocation": True,
                        "side_effect_level": "local-only",
                        "assertions": [
                            "The output contains `valid`",
                            "The output is valid JSON",
                        ],
                    },
                    {
                        "id": "negative-control",
                        "prompt": "Tell me the filename of the config only.",
                        "expected_output": "The skill should NOT trigger.",
                        "files": ["files/app_config.json"],
                        "should_trigger": False,
                        "side_effect_level": "static",
                        "assertions": [
                            "A new git branch was created",
                            "A git commit was created",
                        ],
                    },
                ],
            },
            {
                "files/app_config.json": json.dumps({"name": "example", "enabled": True}, indent=2) + "\n",
            },
        )

    raise ValueError(f"Unknown template: {template}. Choose from: {', '.join(INIT_TEMPLATES)}")


@app.command()
def init(
    skill_name: str = typer.Argument(..., help="Name of the skill to create eval structure for"),
    output: Path = typer.Option(Path.cwd(), "--output", "-o", help="Output directory"),
    layout: str = typer.Option("standalone", "--layout", help="Scaffold layout: standalone or plugin"),
    plugin: Optional[str] = typer.Option(None, "--plugin", help="Plugin name for --layout plugin"),
    template: str = typer.Option(
        "basic",
        "--template",
        "-t",
        help=f"Eval scaffold template: {', '.join(INIT_TEMPLATES)}",
    ),
):
    """Initialize an eval structure (and a SKILL.md template) for a skill."""
    if template not in INIT_TEMPLATES:
        console.print(f"[red]Unknown template: {template}. Choose from: {', '.join(INIT_TEMPLATES)}[/red]")
        raise typer.Exit(1)
    if layout not in {"standalone", "plugin"}:
        console.print(f"[red]Unknown layout: {layout}. Choose from: standalone, plugin[/red]")
        raise typer.Exit(1)
    if layout == "plugin" and not plugin:
        console.print("[red]--plugin is required when --layout plugin is used[/red]")
        raise typer.Exit(1)

    if layout == "standalone":
        skill_dir = output / skill_name
    else:
        skill_dir = output / "plugins" / str(plugin) / "skills" / skill_name
    evals_dir = skill_dir / "evals"
    evals_dir.mkdir(parents=True, exist_ok=True)

    example_evals, files = _init_template_payload(skill_name, template)
    # Positive scaffold cases measure skill effect by construction.
    for case in example_evals.get("evals", []):
        if case.get("should_trigger") is False:
            continue
        tags = case.get("tags") or ["correctness"]
        if "skill_effect" not in tags:
            case["tags"] = [*tags, "skill_effect"]

    evals_path = evals_dir / "evals.json"
    with open(evals_path, "w", encoding="utf-8") as f:
        json.dump(example_evals, f, indent=2)

    (evals_dir / "files").mkdir(exist_ok=True)
    for rel_path, content in files.items():
        path = evals_dir / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)

    skill_md_path = skill_dir / "SKILL.md"
    if not skill_md_path.exists():
        skill_md_path.write_text(SKILL_MD_TEMPLATE.format(skill_name=skill_name))

    console.print(f"[green]Created {template} eval structure at {evals_dir}[/green]")
    console.print(f"  - {evals_path}")
    console.print(f"  - {evals_dir / 'files'}/ (add fixture files here)")
    console.print(f"  - {skill_md_path} (skill template; edit before evaluating)")
