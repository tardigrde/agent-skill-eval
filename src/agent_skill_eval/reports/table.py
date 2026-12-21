"""Rich terminal table report renderers."""

from __future__ import annotations

import json
from pathlib import Path

from rich.console import Console
from rich.markup import escape as markup_escape
from rich.table import Table

from agent_skill_eval.harnesses import strip_terminal_escapes
from agent_skill_eval.reports.metrics import (
    PAIRED_COMPARISON_COLUMNS,
    REPORT_COLUMNS,
    _analysis_lines,
    _benchmark_deltas,
    _benchmark_rows,
    _delta_line,
    _format_pass_rate,
    _paired_comparison_tables,
    _paired_delta_suffix,
)
from agent_skill_eval.summary import leaf_config_dirs as _leaf_config_dirs

console = Console()


def _print_table_report(iter_name: str, benchmark: dict, summary: dict) -> None:
    console.print(f"\n[bold]{iter_name}[/bold]")

    # Delta first (Phase 1 item 12).
    deltas = _benchmark_deltas(benchmark)
    if deltas:
        console.print("\n[bold]Delta (with_skill - without_skill):[/bold]")
        for agent, delta in deltas.items():
            console.print(f"  {agent}: {_delta_line(delta)}{_paired_delta_suffix(benchmark, agent)}")

    for agent, paired_rows in _paired_comparison_tables(benchmark, summary):
        ptable = Table(title=f"Paired Comparison — {agent} (with_skill vs without_skill)")
        pstyles = ["cyan", "green", "yellow", "magenta"]
        for column, style in zip(PAIRED_COMPARISON_COLUMNS, pstyles):
            ptable.add_column(column, style=style)
        for prow in paired_rows:
            ptable.add_row(*prow)
        console.print(ptable)

    table = Table(title="Results Summary")
    styles = ["cyan", "green", "magenta", "yellow", "blue", "white", "bright_cyan"]
    for column, style in zip(REPORT_COLUMNS, styles):
        table.add_column(column, style=style)
    for row in _benchmark_rows(benchmark):
        table.add_row(*row)
    console.print(table)
    analysis = _analysis_lines(summary)
    if analysis:
        console.print("\n[bold]Skill analysis:[/bold]")
        for line in analysis:
            console.print(f"  {line}")


def _print_eval_details(iter_dir: Path, show_evidence: bool, markdown: bool, failures_only: bool = False) -> None:
    for eval_dir in sorted(iter_dir.glob("eval-*")):
        header_printed = False
        for agent_dir in sorted(eval_dir.iterdir()):
            if not agent_dir.is_dir():
                continue
            for config_dir in _leaf_config_dirs(agent_dir):
                grading_path = config_dir / "grading.json"
                if not grading_path.exists():
                    continue
                with open(grading_path, encoding="utf-8") as f:
                    grading = json.load(f)
                summary = grading.get("summary", {})
                if failures_only and summary.get("failed", 0) == 0:
                    continue
                if not header_printed:
                    if markdown:
                        print(f"\n#### {eval_dir.name}\n")
                    else:
                        console.print(f"\n[bold]{eval_dir.name}[/bold]")
                    header_printed = True
                label = f"{agent_dir.name}/{config_dir.relative_to(agent_dir)}"
                skipped = summary.get("skipped", 0)
                skipped_note = f", {skipped} skipped" if skipped else ""
                line = (
                    f"{label}: {summary.get('passed', 0)}/{summary.get('total', 0)} passed "
                    f"({summary.get('pass_rate', 0):.0%}{skipped_note})"
                )
                if markdown:
                    print(f"- {line}")
                else:
                    console.print(f"  {line}")
                if show_evidence:
                    for result in grading.get("assertion_results", []):
                        if result.get("passed"):
                            continue
                        status = "SKIPPED" if result.get("skipped") else "FAIL"
                        detail = f"[{status}] {result.get('text')} — {result.get('evidence')}"
                        if markdown:
                            print(f"  - {strip_terminal_escapes(detail)}")
                        else:
                            style = "yellow" if result.get("skipped") else "red"
                            # Evidence is agent-controlled text; escape it so
                            # markup-like content cannot inject Rich styles.
                            console.print(f"    [{style}]{markup_escape(detail)}[/{style}]")


def _print_run_all_failures(rows: list[dict], *, markdown: bool) -> None:
    for row in rows:
        failed_runs = row.get("failed_runs") or []
        if not failed_runs and not row.get("reason"):
            continue
        if markdown:
            print(f"\n#### {row['skill']}\n")
            if row.get("reason"):
                print(f"- {row['reason']}")
        else:
            console.print(f"\n[bold]{row['skill']}[/bold]")
            if row.get("reason"):
                console.print(f"  {row['reason']}")
        for run in failed_runs:
            label = (
                f"{run.get('eval_id')} / {run.get('agent')} / "
                f"{'with_skill' if run.get('with_skill') else 'without_skill'}"
            )
            pass_rate = _format_pass_rate(run.get("pass_rate"))
            if markdown:
                print(f"- `{label}`: {pass_rate}")
                for assertion in run.get("failed_assertions") or []:
                    print(f"  - {assertion}")
            else:
                console.print(f"  {label}: {pass_rate}")
                for assertion in run.get("failed_assertions") or []:
                    console.print(f"    [red]{assertion}[/red]")
