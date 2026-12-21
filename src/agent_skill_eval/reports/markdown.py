"""Markdown report and archive summary renderers."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from agent_skill_eval.reports.metrics import (
    PAIRED_COMPARISON_COLUMNS,
    REPORT_COLUMNS,
    _analysis_lines,
    _benchmark_deltas,
    _benchmark_rows,
    _delta_line,
    _paired_comparison_tables,
    _paired_delta_suffix,
)
from agent_skill_eval.summary import build_summary_from_artifacts, load_summary


def _print_markdown_report(iter_name: str, benchmark: dict, summary: dict) -> None:
    print(f"\n### {iter_name}\n")
    # Delta first (Phase 1 item 12): the skill effect is the headline,
    # followed by a side-by-side paired table and the per-config summary.
    deltas = _benchmark_deltas(benchmark)
    if deltas:
        print("**Delta (with_skill - without_skill):**\n")
        for agent, delta in deltas.items():
            print(f"- `{agent}`: {_delta_line(delta)}{_paired_delta_suffix(benchmark, agent)}")
        print()
    for agent, paired_rows in _paired_comparison_tables(benchmark, summary):
        print(f"**Paired comparison (`{agent}` — `with_skill` vs `without_skill`):**\n")
        print("| " + " | ".join(PAIRED_COMPARISON_COLUMNS) + " |")
        print("|" + "|".join([" --- "] * len(PAIRED_COMPARISON_COLUMNS)) + "|")
        for prow in paired_rows:
            print("| " + " | ".join(prow) + " |")
        print()
    print("| " + " | ".join(REPORT_COLUMNS) + " |")
    print("|" + "|".join([" --- "] * len(REPORT_COLUMNS)) + "|")
    for row in _benchmark_rows(benchmark):
        print("| " + " | ".join(row) + " |")
    analysis = _analysis_lines(summary)
    if analysis:
        print("\n**Skill analysis:**\n")
        for line in analysis:
            print(f"- {line}")


def _copy_artifact(src: Path, dst: Path) -> bool:
    if not src.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True


def _archive_report_markdown(iter_dir: Path) -> str:
    benchmark_path = iter_dir / "benchmark.json"
    benchmark = json.loads(benchmark_path.read_text()) if benchmark_path.exists() else {}
    summary = load_summary(iter_dir) or build_summary_from_artifacts(iter_dir) or {}
    lines = [
        f"# agent-skill-eval archive: {iter_dir.name}",
        "",
        f"- skill: `{summary.get('skill_name', '')}`",
        f"- iteration: `{summary.get('iteration', '')}`",
        f"- skill_hash: `{summary.get('skill_hash', '')}`",
        f"- runs_completed: `{summary.get('runs_completed', 0)}`",
        f"- failed_runs: `{summary.get('runs_failed_grading', 0)}`",
        f"- tokens_total: `{(summary.get('tokens') or {}).get('total', 0)}`",
        "",
    ]
    archive_deltas = _benchmark_deltas(benchmark)
    if archive_deltas:
        lines.extend(["## Delta (with_skill - without_skill)", ""])
        lines.extend(
            f"- `{agent}`: {_delta_line(delta)}{_paired_delta_suffix(benchmark, agent)}"
            for agent, delta in archive_deltas.items()
        )
        lines.append("")
    for agent, paired_rows in _paired_comparison_tables(benchmark, summary):
        lines.extend(
            [
                f"## Paired comparison ({agent})",
                "",
                "| " + " | ".join(PAIRED_COMPARISON_COLUMNS) + " |",
                "|" + "|".join([" --- "] * len(PAIRED_COMPARISON_COLUMNS)) + "|",
            ]
        )
        for prow in paired_rows:
            lines.append("| " + " | ".join(prow) + " |")
        lines.append("")
    lines.extend(
        [
            "## Benchmark",
            "",
            "| " + " | ".join(REPORT_COLUMNS) + " |",
            "|" + "|".join([" --- "] * len(REPORT_COLUMNS)) + "|",
        ]
    )
    for row in _benchmark_rows(benchmark):
        lines.append("| " + " | ".join(row) + " |")
    analysis = _analysis_lines(summary)
    if analysis:
        lines.extend(["", "## Skill analysis", ""])
        lines.extend(f"- {line}" for line in analysis)
    comparison = iter_dir / "comparison.md"
    if comparison.is_file():
        lines.extend(["", comparison.read_text(encoding="utf-8").strip()])
    return "\n".join(lines) + "\n"
