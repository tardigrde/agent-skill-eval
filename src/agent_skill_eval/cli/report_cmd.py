"""Reporting, comparison, portfolio, archive, and status CLI commands."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Optional

import typer
from rich.table import Table

from agent_skill_eval.cli.app import app, console
from agent_skill_eval.reports import (
    FAILURE_BUCKETS,
    _archive_report_markdown,
    _changed_skill_files,
    _compare_rows,
    _copy_artifact,
    _failed_assertion_counter,
    _format_count_map,
    _format_pass_rates,
    _format_portfolio_latest,
    _format_skill_size,
    _iteration_suffix,
    _load_run_all_manifest,
    _portfolio_rows,
    _print_eval_details,
    _print_html_eval_details,
    _print_html_report,
    _print_markdown_report,
    _print_run_all_failures,
    _print_run_all_html,
    _print_table_report,
    _run_all_rows,
    _run_all_summary_line,
    _warn_schema_version,
    diagnose_iteration,
    render_diagnosis_markdown,
)
from agent_skill_eval.reports.html import (
    _html,
    _html_run_anchors,
    _html_run_entries,
    _print_html_head,
    _print_html_script,
)
from agent_skill_eval.summary import build_summary_from_artifacts, load_summary
from agent_skill_eval.summary import leaf_config_dirs as _leaf_config_dirs


@app.command()
def report(
    workspace: Path = typer.Option(..., "--workspace", "-w", help="Path to workspace containing iteration dirs"),
    iteration: Optional[int] = typer.Option(None, "--iteration", "-i", help="Specific iteration to report on"),
    fmt: str = typer.Option("table", "--format", "-f", help="Output format: table, markdown, or html"),
    show_evidence: bool = typer.Option(
        False, "--show-evidence", help="Show evidence for failed/skipped assertions from grading.json"
    ),
    failures_only: bool = typer.Option(
        False, "--failures-only", help="Only list runs that had at least one failed assertion"
    ),
):
    """Display a summary report of eval results."""
    if not workspace.exists():
        console.print(f"[red]Workspace not found: {workspace}[/red]")
        raise typer.Exit(1)
    if fmt not in ("table", "markdown", "html"):
        console.print(f"[red]Unknown format: {fmt}. Choose 'table', 'markdown', or 'html'.[/red]")
        raise typer.Exit(1)

    if iteration:
        iteration_dirs = [workspace / f"iteration-{iteration}"]
    else:
        # Numeric sort: iteration-10 must follow iteration-2.
        iteration_dirs = sorted(
            (p for p in workspace.glob("iteration-*") if p.is_dir()),
            key=_iteration_suffix,
        )

    if not iteration_dirs:
        console.print("[yellow]No iterations found[/yellow]")
        raise typer.Exit(1)

    markdown = fmt == "markdown"
    if fmt == "html":
        _print_html_head("agent-skill-eval report")
    for iter_dir in iteration_dirs:
        benchmark_path = iter_dir / "benchmark.json"
        if not benchmark_path.exists():
            if fmt == "html":
                print(f'<p class="warning">{_html(f"No benchmark.json in {iter_dir.name} — skipped")}</p>')
            else:
                console.print(f"[yellow]No benchmark.json in {iter_dir.name}[/yellow]")
            continue

        with open(benchmark_path, encoding="utf-8") as f:
            benchmark = json.load(f)
        summary = load_summary(iter_dir) or {}
        _warn_schema_version(summary, f"summary for {iter_dir.name}")

        if fmt == "html":
            entries = list(_html_run_entries(iter_dir, failures_only=failures_only))
            _print_html_report(
                iter_dir.name,
                benchmark,
                summary,
                run_anchors=_html_run_anchors(entries, iter_dir.name),
            )
            _print_html_eval_details(entries, iter_dir.name, show_evidence)
        elif markdown:
            _print_markdown_report(iter_dir.name, benchmark, summary)
            _print_eval_details(iter_dir, show_evidence, markdown, failures_only=failures_only)
            comparison = iter_dir / "comparison.md"
            if comparison.is_file():
                print()
                print(comparison.read_text(encoding="utf-8").strip())
        else:
            _print_table_report(iter_dir.name, benchmark, summary)
            _print_eval_details(iter_dir, show_evidence, markdown, failures_only=failures_only)
    if fmt == "html":
        _print_html_script()
        print("</body></html>")


@app.command(name="archive-run")
def archive_run(
    workspace: Path = typer.Option(..., "--workspace", "-w", help="Path to workspace containing iteration dirs"),
    iteration: Optional[int] = typer.Option(None, "--iteration", "-i", help="Iteration to archive (default latest)"),
    output: Path = typer.Option(..., "--output", "-o", help="Output directory for compact archived artifacts"),
    force: bool = typer.Option(False, "--force", help="Overwrite an existing output directory"),
    include_output: bool = typer.Option(
        False,
        "--include-output",
        help="Also copy outputs/output.txt. Disabled by default because agent output can contain secrets.",
    ),
):
    """Archive compact durable artifacts for one iteration without model calls."""
    if not workspace.exists():
        console.print(f"[red]Workspace not found: {workspace}[/red]")
        raise typer.Exit(1)
    if iteration is None:
        iteration_dirs = sorted(
            (p for p in workspace.glob("iteration-*") if p.is_dir()),
            key=lambda p: int(p.name[len("iteration-") :]) if p.name[len("iteration-") :].isdigit() else -1,
        )
        if not iteration_dirs:
            console.print(f"[red]No iterations found under {workspace}[/red]")
            raise typer.Exit(1)
        iter_dir = iteration_dirs[-1]
    else:
        iter_dir = workspace / f"iteration-{iteration}"
        if not iter_dir.exists():
            console.print(f"[red]Iteration directory not found: {iter_dir}[/red]")
            raise typer.Exit(1)

    if output.exists():
        if not force:
            console.print(f"[red]Output already exists: {output}. Pass --force to replace it.[/red]")
            raise typer.Exit(1)
        shutil.rmtree(output)
    output.mkdir(parents=True)

    copied: list[str] = []
    for name in (
        "summary.json",
        "benchmark.json",
        "cleanup.json",
        "evals_meta.json",
        "progress.jsonl",
        "comparison.json",
        "comparison.md",
    ):
        if _copy_artifact(iter_dir / name, output / name):
            copied.append(name)
    (output / "report.md").write_text(_archive_report_markdown(iter_dir), encoding="utf-8")
    copied.append("report.md")

    runs_dir = output / "runs"
    for eval_dir in sorted(iter_dir.glob("eval-*")):
        for agent_dir in sorted(p for p in eval_dir.iterdir() if p.is_dir()):
            for config_dir in _leaf_config_dirs(agent_dir):
                rel = config_dir.relative_to(iter_dir)
                for name in ("grading.json", "timing.json", "run_meta.json", "trajectory.json"):
                    if _copy_artifact(config_dir / name, runs_dir / rel / name):
                        copied.append(f"runs/{rel}/{name}")
                if include_output:
                    if _copy_artifact(config_dir / "outputs" / "output.txt", runs_dir / rel / "output.txt"):
                        copied.append(f"runs/{rel}/output.txt")

    manifest = {
        "source_iteration": str(iter_dir),
        "output": str(output),
        "include_output": include_output,
        "copied_files": copied,
    }
    (output / "archive-manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    console.print(f"[green]Archived {len(copied)} artifact(s) to {output}[/green]")


@app.command(name="report-all")
def report_all(
    workspace: Path = typer.Option(..., "--workspace", "-w", help="Path to run-all workspace"),
    iteration: Optional[int] = typer.Option(None, "--iteration", "-i", help="Specific run-all iteration to report on"),
    fmt: str = typer.Option("table", "--format", "-f", help="Output format: table, markdown, html, or json"),
    failures_only: bool = typer.Option(False, "--failures-only", help="Only show suites with failures or errors"),
):
    """Display a repo-level report from a run-all aggregate manifest."""
    if fmt not in ("table", "markdown", "html", "json"):
        console.print(f"[red]Unknown format: {fmt}. Choose 'table', 'markdown', 'html', or 'json'.[/red]")
        raise typer.Exit(1)

    manifest_path, manifest = _load_run_all_manifest(workspace, iteration)
    rows = _run_all_rows(manifest, failures_only=failures_only)

    if fmt == "json":
        print(json.dumps(manifest, indent=2))
        return
    if fmt == "html":
        _print_run_all_html(manifest_path, manifest, rows)
        return
    if fmt == "markdown":
        print(f"\n### {manifest_path.name}\n")
        print(_run_all_summary_line(manifest))
        print(
            "\n| Skill | Status | Planned | Completed | Failed Runs | Errors | Incomplete | Skipped "
            "| Duration | Tokens | Cost | Pass Rates |"
        )
        print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
        for row in rows:
            planned = row.get("planned", row.get("cases", ""))
            print(
                f"| {row['skill']} | {row['status']} | {planned} | {row['completed']} | "
                f"{row['failed']} | {row['errors']} | {row.get('incomplete', 0)} | {row.get('skipped', 0)} | "
                f"{row['duration']} | {row['tokens']} | {row['cost']} | {row['pass_rates']} |"
            )
        _print_run_all_failures(rows, markdown=True)
        return

    console.print(f"[bold]{manifest_path.name}[/bold]")
    console.print(_run_all_summary_line(manifest))
    table = Table(title="Run-all Results")
    for column in [
        "Skill",
        "Status",
        "Planned",
        "Completed",
        "Failed Runs",
        "Errors",
        "Incomplete",
        "Skipped",
        "Duration",
        "Tokens",
        "Cost",
        "Pass Rates",
    ]:
        table.add_column(column)
    for row in rows:
        table.add_row(
            row["skill"],
            row["status"],
            str(row.get("planned", row.get("cases", ""))),
            str(row["completed"]),
            str(row["failed"]),
            str(row["errors"]),
            str(row.get("incomplete", 0)),
            str(row.get("skipped", 0)),
            row["duration"],
            row["tokens"],
            row["cost"],
            row["pass_rates"],
        )
    console.print(table)
    _print_run_all_failures(rows, markdown=False)


@app.command()
def portfolio(
    root: Path = typer.Option(Path.cwd(), "--root", "-r", help="Directory to search for skills and eval suites"),
    workspace: Optional[Path] = typer.Option(
        None,
        "--workspace",
        "-w",
        help="Optional eval workspace to include latest local run status per skill",
    ),
    fmt: str = typer.Option("table", "--format", "-f", help="Output format: table, markdown, or json"),
):
    """Report skill portfolio coverage, size, and latest local run status."""
    if fmt not in ("table", "markdown", "json"):
        console.print(f"[red]Unknown format: {fmt}. Choose 'table', 'markdown', or 'json'.[/red]")
        raise typer.Exit(1)

    rows = _portfolio_rows(root, workspace)
    payload = {
        "root": str(root),
        "workspace": str(workspace) if workspace else None,
        "skills": len(rows),
        "paired": sum(1 for row in rows if row["status"] == "paired"),
        "missing_evals": sum(1 for row in rows if row["status"] == "missing-evals"),
        "problems": sum(1 for row in rows if row["status"] == "problem" or row["eval_status"] == "invalid"),
        "rows": rows,
    }

    if fmt == "json":
        print(json.dumps(payload, indent=2))
        return

    if fmt == "markdown":
        print(f"\n### Skill Portfolio ({root})\n")
        print(
            f"{payload['skills']} skill(s), {payload['paired']} paired, "
            f"{payload['missing_evals']} missing evals, {payload['problems']} problem(s).\n"
        )
        print("| Skill | Status | Cases | Assertions | LLM | Side Effects | Size | Latest Run | Pass Rates | Next |")
        print("| --- | --- | ---: | ---: | ---: | --- | ---: | --- | --- | --- |")
        for row in rows:
            print(
                f"| {row['skill']} | {row['status']} | {row['eval_cases'] or 0} | "
                f"{row['assertions'] or 0} | {row['llm_assertions'] or 0} | "
                f"{_format_count_map(row['side_effect_counts'])} | {_format_skill_size(row['skill_size'])} | "
                f"{_format_portfolio_latest(row['latest_run'])} | {_format_pass_rates(row['pass_rates'])} | "
                f"{row['next']} |"
            )
        return

    console.print(f"[bold]Skill Portfolio[/bold] {root}")
    console.print(
        f"{payload['skills']} skill(s), {payload['paired']} paired, "
        f"{payload['missing_evals']} missing evals, {payload['problems']} problem(s)."
    )
    if rows:
        console.print("skills: " + ", ".join(row["skill"] for row in rows))
        console.print("next: " + ", ".join(f"{row['skill']}={row['next']}" for row in rows))
    table = Table(title="Portfolio")
    portfolio_columns = [
        "Skill",
        "Status",
        "Cases",
        "Assertions",
        "LLM",
        "Side Effects",
        "Size",
        "Latest",
        "Pass Rates",
        "Next",
    ]
    for column in portfolio_columns:
        table.add_column(column)
    for row in rows:
        table.add_row(
            row["skill"],
            row["status"],
            str(row["eval_cases"] or 0),
            str(row["assertions"] or 0),
            str(row["llm_assertions"] or 0),
            _format_count_map(row["side_effect_counts"]),
            _format_skill_size(row["skill_size"]),
            _format_portfolio_latest(row["latest_run"]),
            _format_pass_rates(row["pass_rates"]),
            row["next"],
        )
    console.print(table)


@app.command()
def compare(
    workspace: Path = typer.Option(..., "--workspace", "-w", help="Path to workspace containing iteration dirs"),
    iteration_a: int = typer.Argument(..., help="Baseline iteration number"),
    iteration_b: int = typer.Argument(..., help="Comparison iteration number"),
    fmt: str = typer.Option("table", "--format", "-f", help="Output format: table, markdown, or json"),
):
    """Compare benchmark results between two iterations of the same skill."""
    if fmt not in ("table", "markdown", "json"):
        console.print(f"[red]Unknown format: {fmt}. Choose 'table', 'markdown', or 'json'.[/red]")
        raise typer.Exit(1)
    benchmarks = {}
    summaries = {}
    for n in (iteration_a, iteration_b):
        iter_dir = workspace / f"iteration-{n}"
        path = iter_dir / "benchmark.json"
        if not path.exists():
            console.print(f"[red]No benchmark.json for iteration-{n} in {workspace}[/red]")
            raise typer.Exit(1)
        with open(path, encoding="utf-8") as f:
            benchmarks[n] = json.load(f)
        summaries[n] = load_summary(iter_dir) or build_summary_from_artifacts(iter_dir) or {}

    hash_a = summaries[iteration_a].get("skill_hash")
    hash_b = summaries[iteration_b].get("skill_hash")
    if fmt != "json" and hash_a and hash_b and hash_a != hash_b:
        console.print(
            f"[yellow]Warning: skill hashes differ between iterations "
            f"({hash_a[:12]} vs {hash_b[:12]}). Deltas include skill content changes.[/yellow]"
        )

    def _agent_models_for(n: int) -> dict[str, str]:
        models: dict[str, str] = {}
        for meta_path in sorted((workspace / f"iteration-{n}").rglob("run_meta.json")):
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            agent_name = str(meta.get("agent") or "")
            model_name = meta.get("model")
            if agent_name and isinstance(model_name, str) and model_name:
                models.setdefault(agent_name, model_name)
        return models

    agent_models_a = _agent_models_for(iteration_a)
    agent_models_b = _agent_models_for(iteration_b)
    if fmt != "json":
        # Trend gating (Phase 1 item 12): a trend across different agent
        # configurations or models is not a trend. Warn when either differs.
        configs_a = set((benchmarks[iteration_a].get("run_summary") or {}).keys())
        configs_b = set((benchmarks[iteration_b].get("run_summary") or {}).keys())
        if configs_a != configs_b:
            console.print(
                f"[yellow]Warning: agent configurations differ between iterations "
                f"({sorted(configs_a)} vs {sorted(configs_b)}); treat this as a comparison, not a trend.[/yellow]"
            )
        shared_agents = set(agent_models_a) & set(agent_models_b)
        changed_models = {
            agent: (agent_models_a[agent], agent_models_b[agent])
            for agent in shared_agents
            if agent_models_a[agent] != agent_models_b[agent]
        }
        if changed_models:
            detail = ", ".join(f"{agent}: {old} -> {new}" for agent, (old, new) in sorted(changed_models.items()))
            console.print(
                f"[yellow]Warning: agent models differ between iterations ({detail}); "
                "treat this as a comparison, not a trend.[/yellow]"
            )

    rows = _compare_rows(benchmarks[iteration_a], benchmarks[iteration_b])
    failed_a = _failed_assertion_counter(summaries[iteration_a])
    failed_b = _failed_assertion_counter(summaries[iteration_b])
    changed_files = _changed_skill_files(summaries[iteration_a], summaries[iteration_b])
    size_a = summaries[iteration_a].get("skill_size") or {}
    size_b = summaries[iteration_b].get("skill_size") or {}
    bytes_a = size_a.get("bytes")
    bytes_b = size_b.get("bytes")
    words_a = size_a.get("words")
    words_b = size_b.get("words")
    skill_md_words_a = (size_a.get("skill_md") or {}).get("words")
    skill_md_words_b = (size_b.get("skill_md") or {}).get("words")

    payload: dict[str, Any] = {
        "workspace": str(workspace),
        "iteration_a": iteration_a,
        "iteration_b": iteration_b,
        "skill_hash_a": hash_a,
        "skill_hash_b": hash_b,
        "agent_models_a": agent_models_a,
        "agent_models_b": agent_models_b,
        "skill_size_a": size_a,
        "skill_size_b": size_b,
        "skill_size_delta": {
            "bytes": (bytes_b - bytes_a) if bytes_a is not None and bytes_b is not None else None,
            "words": (words_b - words_a) if words_a is not None and words_b is not None else None,
            "skill_md_words": (
                (skill_md_words_b - skill_md_words_a)
                if skill_md_words_a is not None and skill_md_words_b is not None
                else None
            ),
        },
        "changed_skill_files": changed_files,
        "failed_assertion_delta": {
            assertion: failed_b.get(assertion, 0) - failed_a.get(assertion, 0)
            for assertion in sorted(set(failed_a) | set(failed_b))
        },
        "rows": rows,
    }

    if fmt == "json":
        print(json.dumps(payload, indent=2))
        return

    def pct(value) -> str:
        return f"{value:.1%}" if value is not None else "-"

    def pct_delta(value) -> str:
        return f"{value:+.1%}" if value is not None else "-"

    def num(value, suffix: str = "") -> str:
        return f"{value:+.1f}{suffix}" if value is not None else "-"

    if fmt == "markdown":
        print(f"\n### iteration-{iteration_a} vs iteration-{iteration_b}\n")
        print(
            "| Configuration | Pass A | Pass B | Pass Δ | Full Pass A | Full Pass B | "
            "pass@k A | pass@k B | Time Δ (s) | Tokens Δ | Cost Δ |"
        )
        print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for row in rows:
            print(
                f"| {row['configuration']} | {pct(row['pass_rate_a'])} | {pct(row['pass_rate_b'])} | "
                f"{pct_delta(row['pass_rate_delta'])} | "
                f"{pct(row['full_pass_a'])} | {pct(row['full_pass_b'])} | "
                f"{pct(row['pass_at_k_a'])} | {pct(row['pass_at_k_b'])} | "
                f"{num(row['time_delta'])} | {num(row['tokens_delta'])} | {row['cost_delta']} |"
            )
        print()
        print(f"- skill_hash: `{str(hash_a or '')[:12]}` -> `{str(hash_b or '')[:12]}`")
        skill_size_words_line = (
            f"- skill_size words: {size_a.get('words', '-')} -> {size_b.get('words', '-')} "
            f"({payload['skill_size_delta']['words']:+} words)"
            if payload["skill_size_delta"]["words"] is not None
            else "- skill_size words: n/a"
        )
        print(skill_size_words_line)
        print(
            f"- SKILL.md words: {(size_a.get('skill_md') or {}).get('words', '-')} -> "
            f"{(size_b.get('skill_md') or {}).get('words', '-')} "
            f"({payload['skill_size_delta']['skill_md_words']:+} words)"
            if payload["skill_size_delta"]["skill_md_words"] is not None
            else "- SKILL.md words: n/a"
        )
        if changed_files:
            print("- changed skill files: " + ", ".join(f"`{path}`" for path in changed_files))
        if payload["failed_assertion_delta"]:
            print("- failed assertion deltas:")
            for assertion, delta in payload["failed_assertion_delta"].items():
                print(f"  - {delta:+}: {assertion}")
        return

    table = Table(title=f"iteration-{iteration_a} vs iteration-{iteration_b}")
    for column, style, min_width in [
        ("Config", "cyan", None),
        (f"Pass {iteration_a}", "green", 6),
        (f"Pass {iteration_b}", "green", 6),
        ("Pass Δ", "magenta", 6),
        ("Full Δ", "magenta", 6),
        ("Time Δ", "yellow", None),
        ("Tokens Δ", "blue", None),
        ("Cost Δ", "white", None),
    ]:
        table.add_column(column, style=style, no_wrap=True, min_width=min_width)
    for row in rows:
        full_delta = (
            row["full_pass_b"] - row["full_pass_a"]
            if row["full_pass_a"] is not None and row["full_pass_b"] is not None
            else None
        )
        table.add_row(
            row["configuration"],
            pct(row["pass_rate_a"]),
            pct(row["pass_rate_b"]),
            pct_delta(row["pass_rate_delta"]),
            pct_delta(full_delta),
            num(row["time_delta"]),
            num(row["tokens_delta"]),
            row["cost_delta"],
        )
    console.print(table)
    if rows:
        deltas = []
        for row in rows:
            delta = pct_delta(row["pass_rate_delta"])
            deltas.append(f"{row['configuration']} {delta}")
        console.print("pass_delta: " + ", ".join(deltas))
    if size_a or size_b:
        skill_md_a = (size_a.get("skill_md") or {}).get("words", "-")
        skill_md_b = (size_b.get("skill_md") or {}).get("words", "-")
        console.print(
            f"skill_size: words {size_a.get('words', '-')} -> {size_b.get('words', '-')} "
            f"(SKILL.md {skill_md_a} -> {skill_md_b})"
        )
    if changed_files:
        console.print("changed skill files: " + ", ".join(changed_files))
    if payload["failed_assertion_delta"]:
        console.print("failed assertion deltas:")
        for assertion, delta in payload["failed_assertion_delta"].items():
            console.print(f"  {delta:+}: {assertion}")


@app.command()
def status(
    workspace: Path = typer.Option(..., "--workspace", "-w", help="Path to workspace containing iteration dirs"),
    iteration: Optional[int] = typer.Option(None, "--iteration", "-i", help="Iteration to show (default: latest)"),
):
    """Show the latest run's summary (pass rate, failures, tokens, cost, cleanup) without any model call.

    Reads the iteration's ``summary.json``; for runs that predate it, a
    reduced summary is rebuilt from the saved artifacts.
    """
    if not workspace.exists():
        console.print(f"[red]Workspace not found: {workspace}[/red]")
        raise typer.Exit(1)

    if iteration is not None:
        iter_dir = workspace / f"iteration-{iteration}"
        if not iter_dir.exists():
            console.print(f"[red]Iteration directory not found: {iter_dir}[/red]")
            raise typer.Exit(1)
    else:
        iteration_dirs = sorted(
            (p for p in workspace.glob("iteration-*") if p.is_dir()),
            key=lambda p: int(p.name[len("iteration-") :]) if p.name[len("iteration-") :].isdigit() else -1,
        )
        if not iteration_dirs:
            console.print(f"[yellow]No iterations found under {workspace}[/yellow]")
            raise typer.Exit(1)
        iter_dir = iteration_dirs[-1]

    summary = load_summary(iter_dir)
    if summary is None:
        summary = build_summary_from_artifacts(iter_dir)
        if summary is None:
            console.print(f"[red]No summary.json and no readable artifacts in {iter_dir}[/red]")
            raise typer.Exit(1)
        console.print("[yellow]No summary.json (run predates it); rebuilt a reduced summary from artifacts.[/yellow]")

    console.print(f"\n[bold]{iter_dir}[/bold]")
    # `or`-defaults everywhere below: summary.json fields can be
    # present-but-null (hand-edited or partially written files).
    console.print(
        f"skill={summary.get('skill_name')} iteration={summary.get('iteration')} "
        f"agents={','.join(summary.get('agents') or [])} "
        f"eval_ids={','.join(str(e) for e in summary.get('eval_ids') or [])}"
    )
    if summary.get("skill_hash"):
        console.print(f"skill_hash={summary['skill_hash']}")
    if summary.get("side_effect_levels"):
        console.print(f"side_effect_levels={','.join(summary.get('side_effect_levels') or [])}")
    console.print(
        f"runs: {summary.get('runs_completed') or 0} completed, "
        f"{summary.get('runs_failed_grading') or 0} with failed assertions, "
        f"{len(summary.get('errors') or [])} errored, "
        f"{len(summary.get('skipped_runs') or [])} skipped; "
        f"duration {summary.get('duration_seconds') or 0:.0f}s"
    )

    pass_rates = summary.get("pass_rates") or {}
    if pass_rates:
        table = Table(title="Pass rates")
        table.add_column("Configuration", style="cyan")
        table.add_column("Pass rate", style="green")
        for config, rate in pass_rates.items():
            table.add_row(config, f"{rate:.1%}" if rate is not None else "-")
        console.print(table)

    tokens = summary.get("tokens") or {}
    if tokens:
        reasoning = tokens.get("reasoning_output")
        reasoning_str = f" (reasoning={reasoning:,})" if reasoning is not None else ""
        console.print(
            f"tokens: input={tokens.get('input', 0):,} "
            f"(cached={tokens.get('cached', 0):,}, {tokens.get('cached_pct', 0):.0%}; "
            f"non-cached={tokens.get('non_cached_input', 0):,}) "
            f"output={tokens.get('output', 0):,}{reasoning_str} total={tokens.get('total', 0):,}"
        )
    cost = summary.get("cost") or {}
    total_cost = cost.get("total_usd")
    cost_str = f"{total_cost:.4f} USD" if total_cost is not None else "unavailable"
    console.print(f"cost: {cost_str} ({cost.get('runs_with_cost', 0)}/{cost.get('runs_total', 0)} runs reported cost)")

    for failed in summary.get("failed_runs") or []:
        config = "with_skill" if failed.get("with_skill") else "without_skill"
        console.print(
            f"  [red]FAILED {failed.get('eval_id')}/{failed.get('agent')}/{config}: "
            f"{', '.join(failed.get('failed_assertions') or []) or 'see grading.json'}[/red]"
        )
    for skipped in summary.get("skipped_runs") or []:
        console.print(f"  [yellow]SKIPPED {skipped.get('run')}: {skipped.get('reason')}[/yellow]")
    for error in summary.get("errors") or []:
        console.print(f"  [red]ERROR {error.get('run')}: {error.get('error')}[/red]")

    budget = summary.get("budget") or {}
    for exceeded in budget.get("exceeded_runs") or []:
        config = "with_skill" if exceeded.get("with_skill") else "without_skill"
        console.print(
            f"  [yellow]BUDGET {exceeded.get('eval_id')}/{exceeded.get('agent')}/{config}: "
            f"{exceeded.get('reason')}[/yellow]"
        )

    stability = summary.get("stability") or {}
    flaky = stability.get("flaky_groups") or []
    if flaky:
        console.print(f"[yellow]stability: {len(flaky)} flaky group(s)[/yellow]")
        for group in flaky:
            config = "with_skill" if group.get("with_skill") else "without_skill"
            console.print(
                f"  [yellow]{group.get('eval_id')}/{group.get('agent')}/{config}: "
                f"{group.get('full_passes')}/{group.get('runs')} full passes[/yellow]"
            )
    elif stability.get("groups"):
        console.print(f"stability: no flaky groups across {len(stability.get('groups') or [])} group(s)")

    cleanup_info = summary.get("cleanup") or {}
    branches = cleanup_info.get("remote_branches") or []
    prs = cleanup_info.get("pr_numbers") or []
    mrs = cleanup_info.get("merge_request_numbers") or []
    if branches or prs or mrs:
        console.print(
            f"[yellow]side effects recorded: {len(branches)} remote branch(es), "
            f"{len(prs)} PR(s), {len(mrs)} MR(s) — "
            f"run 'agent-skill-eval cleanup' to remove them[/yellow]"
        )
    else:
        console.print("side effects recorded: none")

    hooks_info = summary.get("hooks") or {}
    for stage, records in hooks_info.items():
        failures = [r for r in records if r.get("exit_code") != 0]
        state = f"[red]{len(failures)} failed[/red]" if failures else "ok"
        console.print(f"hooks ({stage}): {len(records)} ran, {state}")


@app.command()
def diagnose(
    workspace: Path = typer.Option(
        ...,
        "--workspace",
        "-w",
        help="Path to an iteration directory or skill workspace containing iteration-* dirs",
    ),
    iteration: Optional[int] = typer.Option(None, "--iteration", "-i", help="Iteration number (default: latest)"),
    fmt: str = typer.Option("table", "--format", "-f", help="Output format: table, markdown, or json"),
):
    """Classify failed and errored runs into actionable failure buckets."""
    if fmt not in ("table", "markdown", "json"):
        console.print(f"[red]Unknown format: {fmt}. Choose 'table', 'markdown', or 'json'.[/red]")
        raise typer.Exit(1)
    if not workspace.exists():
        console.print(f"[red]Workspace not found: {workspace}[/red]")
        raise typer.Exit(1)

    if (workspace / "evals_meta.json").is_file() or any(workspace.glob("eval-*")):
        iter_dir = workspace
    elif iteration is not None:
        iter_dir = workspace / f"iteration-{iteration}"
    else:
        iters = sorted((p for p in workspace.glob("iteration-*") if p.is_dir()), key=_iteration_suffix)
        if not iters:
            console.print(f"[red]No iteration directories found in {workspace}[/red]")
            raise typer.Exit(1)
        iter_dir = iters[-1]

    if not iter_dir.exists():
        console.print(f"[red]Iteration directory not found: {iter_dir}[/red]")
        raise typer.Exit(1)

    payload = diagnose_iteration(iter_dir)
    if fmt == "json":
        print(json.dumps(payload, indent=2))
        return
    if fmt == "markdown":
        print(render_diagnosis_markdown(payload), end="")
        return

    console.print(
        f"[bold]Diagnosis[/bold] {iter_dir} — "
        f"{payload['passed_runs']}/{payload['total_runs']} passed, {payload['failed_runs']} failed/errored"
    )
    bucket_table = Table(title="Failure Buckets")
    bucket_table.add_column("Bucket", style="cyan")
    bucket_table.add_column("Count", justify="right")
    for bucket in FAILURE_BUCKETS:
        count = int(payload["bucket_counts"].get(bucket, 0))
        if count > 0:
            bucket_table.add_row(bucket, str(count))
    if payload["failed_runs"] == 0:
        bucket_table.add_row("(none)", "0")
    console.print(bucket_table)

    if payload["items"]:
        detail_table = Table(title="Failed / Errored Runs")
        detail_table.add_column("Bucket", style="red")
        detail_table.add_column("Eval", style="cyan")
        detail_table.add_column("Agent", style="magenta")
        detail_table.add_column("Arm")
        detail_table.add_column("Reason")
        for item in payload["items"]:
            arm = "with_skill" if item["with_skill"] else "without_skill"
            detail_table.add_row(item["bucket"], str(item["eval_id"]), item["agent"], arm, item["reason"])
        console.print(detail_table)
