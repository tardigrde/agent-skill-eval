"""Benchmark metrics, run-all aggregation, comparison, and portfolio rows."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console

from agent_skill_eval.discovery import _discover_eval_suites, _discover_skills, _skill_eval_pairs
from agent_skill_eval.skills import SkillInstaller
from agent_skill_eval.summary import build_summary_from_artifacts, load_summary
from agent_skill_eval.summary import leaf_config_dirs as _leaf_config_dirs
from agent_skill_eval.validation import EvalSuiteValidationError, load_and_validate_suite

console = Console()


def _eval_id_for_dir(eval_dir: Path) -> str:
    """Recover the original eval id, which may differ from the sanitized dir."""
    for meta_path in sorted(eval_dir.rglob("run_meta.json")):
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if data.get("eval_id") is not None:
            return str(data["eval_id"])
    return eval_dir.name[len("eval-") :]


def _collect_results(workspace: Path) -> dict[str, dict]:
    """Reconstruct per-run results for benchmark recompute.

    Reads ``run_meta.json`` written by ``_run_single`` to recover the real
    agent and ``with_skill`` flag (the directory layout now includes the
    agent, but we use the metadata file as the source of truth). Falls back
    to ``"unknown"`` only if the metadata is missing, and disambiguates
    collisions by including the agent directory name in the key.
    """
    results: dict[str, dict] = {}
    # should_trigger lives on the eval case, recorded in evals_meta.json.
    trigger_by_eval: dict[str, bool] = {}
    evals_meta_path = workspace / "evals_meta.json"
    if evals_meta_path.exists():
        try:
            evals_meta = json.loads(evals_meta_path.read_text(encoding="utf-8"))
            for case in evals_meta.get("evals", []):
                trigger_by_eval[str(case.get("id"))] = bool(case.get("should_trigger", True))
        except (OSError, json.JSONDecodeError):
            trigger_by_eval = {}
    for eval_dir in sorted(workspace.glob("eval-*")):
        for agent_dir in sorted(eval_dir.iterdir()):
            if not agent_dir.is_dir():
                continue
            for config_dir in _leaf_config_dirs(agent_dir):
                grading_path = config_dir / "grading.json"
                timing_path = config_dir / "timing.json"
                if not grading_path.exists() or not timing_path.exists():
                    continue
                with open(grading_path, encoding="utf-8") as f:
                    grading = json.load(f)
                with open(timing_path, encoding="utf-8") as f:
                    timing = json.load(f)

                meta_path = config_dir / "run_meta.json"
                agent = "unknown"
                with_skill = "with_skill" in config_dir.parts
                eval_id = _eval_id_for_dir(eval_dir)
                skill_invoked = None
                model = None
                run_index = 1
                if config_dir.name.startswith("run-"):
                    try:
                        run_index = int(config_dir.name[len("run-") :])
                    except ValueError:
                        run_index = 1
                if meta_path.exists():
                    try:
                        meta = json.loads(meta_path.read_text())
                        agent = meta.get("agent", "unknown")
                        with_skill = bool(meta.get("with_skill", with_skill))
                        eval_id = meta.get("eval_id", eval_id)
                        side_effect_level = meta.get("side_effect_level", "local-only")
                        skill_hash = meta.get("skill_hash")
                        skill_invoked = meta.get("skill_invoked")
                        model = meta.get("model")
                        run_index = int(meta.get("run_index") or run_index)
                    except (json.JSONDecodeError, ValueError):
                        console.print(f"  [yellow]Could not parse {meta_path}; marking agent as unknown[/yellow]")
                        side_effect_level = "local-only"
                        skill_hash = None
                else:
                    console.print(f"  [yellow]No run_meta.json in {config_dir}; agent identity unknown[/yellow]")
                    side_effect_level = "local-only"
                    skill_hash = None

                # Include the path relative to the eval dir in the key to
                # avoid collisions when metadata is missing.
                key = f"{eval_dir.name}-{agent}-{'-'.join(config_dir.relative_to(eval_dir).parts)}"
                if key in results:
                    console.print(f"  [yellow]Duplicate result key {key} for {config_dir}; skipping[/yellow]")
                    continue
                results[key] = {
                    "eval_id": eval_id,
                    "agent": agent,
                    "with_skill": with_skill,
                    "side_effect_level": side_effect_level,
                    "skill_hash": skill_hash,
                    "timing": timing,
                    "grading": grading,
                    "skill_invoked": skill_invoked,
                    "run_index": run_index,
                    "model": model,
                    "should_trigger": trigger_by_eval.get(str(eval_id), True),
                }
    return results


def _benchmark_rows(benchmark: dict) -> list[tuple[str, ...]]:
    rows: list[tuple[str, ...]] = []
    for config, stats in benchmark.get("run_summary", {}).items():
        pass_rate = stats.get("pass_rate", {})
        time_s = stats.get("time_seconds", {})
        tokens = stats.get("tokens", {})
        # None/absent means cost is unavailable for these runs (e.g. codex
        # without --pricing-config), which is different from a real $0.
        cost = stats.get("cost_usd")
        cost_str = f"{cost.get('median', 0):.4f} / {cost.get('p90', 0):.4f}" if cost else "n/a"
        hat = stats.get("pass_hat_k", stats.get("full_pass_rate", 0.0))
        low = stats.get("pass_hat_k_wilson_low", 0.0)
        high = stats.get("pass_hat_k_wilson_high", 1.0)
        cases = stats.get("cases")
        incomplete = stats.get("incomplete_cases", 0)
        if cases == 0:
            pass_hat = f"n/a ({incomplete} incomplete)"
        elif cases is None:
            pass_hat = f"{hat:.0%} [{low:.0%}-{high:.0%}] k={stats.get('k', 1)}"
        else:
            pass_hat = f"{hat:.0%} [{low:.0%}-{high:.0%}] n={cases - incomplete} k={stats.get('k', 1)}"
        rows.append(
            (
                config,
                f"{pass_rate.get('mean', 0):.1%} +/- {pass_rate.get('stddev', 0):.1%}",
                pass_hat,
                f"{time_s.get('median', 0):.1f} / {time_s.get('p90', 0):.1f}",
                f"{tokens.get('median', 0):.0f} / {tokens.get('p90', 0):.0f}",
                str(stats.get("skipped_assertions", 0)),
                cost_str,
            )
        )
    return rows


def _analysis_lines(summary: dict) -> list[str]:
    lines: list[str] = []
    for config, trigger in (summary.get("trigger_rate") or {}).items():
        positive = trigger.get("positive") or {}
        negative = trigger.get("negative") or {}
        lines.append(
            f"`{config}` trigger: positive {positive.get('rate')} "
            f"({positive.get('invoked')}/{positive.get('known')} known, "
            f"{positive.get('unknown')} unknown); negative {negative.get('rate')} "
            f"({negative.get('invoked')}/{negative.get('known')} known, "
            f"{negative.get('unknown')} unknown)"
        )
    for config, tags in (summary.get("tag_pass_rates") or {}).items():
        rendered = ", ".join(f"{tag} {rate:.1%}" for tag, rate in tags.items())
        lines.append(f"`{config}` pass by tag: {rendered}")
    for config, access in (summary.get("out_of_workspace") or {}).items():
        examples = ", ".join((access.get("examples") or [])[:3])
        lines.append(
            f"`{config}` out-of-workspace: {access.get('runs_with_access')}/"
            f"{access.get('total')} runs" + (f"; e.g. {examples}" if examples else "")
        )
    return lines


def _delta_line(delta: dict) -> str:
    cost = delta.get("cost_usd")
    cost_str = f"{cost:+.4f} USD" if cost is not None else "n/a"
    return (
        f"pass rate {delta.get('pass_rate', 0):+.1%}, "
        f"time {delta.get('time_seconds', 0):+.1f}s, tokens {delta.get('tokens', 0):+.0f}, "
        f"cost {cost_str}"
    )


def _paired_delta_suffix(benchmark: dict, agent: str) -> str:
    """Equal-case-weight paired summary for one agent, when present."""
    paired = (benchmark.get("paired") or {}).get(agent)
    if not paired:
        return ""
    mean_delta = paired.get("mean_case_delta")
    if mean_delta is None:
        return ""
    wins = paired.get("wins", 0)
    losses = paired.get("losses", 0)
    ties = paired.get("ties", 0)
    suffix = f"; paired case-mean {mean_delta:+.1%} (W{wins}/L{losses}/T{ties})"
    if paired.get("inferential_enabled") and paired.get("mean_case_delta_ci_low") is not None:
        suffix += f" 95% CI [{paired['mean_case_delta_ci_low']:+.1%}, {paired['mean_case_delta_ci_high']:+.1%}]"
    return suffix


def _benchmark_deltas(benchmark: dict) -> dict[str, dict]:
    deltas = benchmark.get("deltas") or {}
    if not deltas and benchmark.get("delta"):
        deltas = {"all": benchmark["delta"]}
    return deltas


def _metric_mean(benchmark: dict, config: str, field: str):
    return ((benchmark.get("run_summary") or {}).get(config, {}).get(field) or {}).get("mean")


def _config_stats(benchmark: dict, config: str) -> dict:
    return (benchmark.get("run_summary") or {}).get(config, {})


def _format_cost_delta(a_stats: dict, b_stats: dict) -> str:
    a = (a_stats.get("cost_usd") or {}).get("mean")
    b = (b_stats.get("cost_usd") or {}).get("mean")
    if a is None or b is None:
        return "-"
    return f"{b - a:+.4f}"


def _failed_assertion_counter(summary: dict) -> Counter[str]:
    counter: Counter[str] = Counter()
    for run in summary.get("failed_runs") or []:
        for assertion in run.get("failed_assertions") or []:
            counter[str(assertion)] += 1
    return counter


def _skill_file_index(summary: dict) -> dict[str, str]:
    return {
        item.get("path", ""): item.get("sha256", "")
        for item in ((summary.get("skill_size") or {}).get("content_files") or [])
        if item.get("path")
    }


def _changed_skill_files(summary_a: dict, summary_b: dict) -> list[str]:
    files_a = _skill_file_index(summary_a)
    files_b = _skill_file_index(summary_b)
    changed = []
    for path in sorted(set(files_a) | set(files_b)):
        if files_a.get(path) != files_b.get(path):
            changed.append(path)
    return changed


def _compare_rows(benchmark_a: dict, benchmark_b: dict) -> list[dict]:
    configs = sorted(set((benchmark_a.get("run_summary") or {})) | set((benchmark_b.get("run_summary") or {})))
    rows: list[dict] = []
    for config in configs:
        stats_a = _config_stats(benchmark_a, config)
        stats_b = _config_stats(benchmark_b, config)
        pass_a = _metric_mean(benchmark_a, config, "pass_rate")
        pass_b = _metric_mean(benchmark_b, config, "pass_rate")
        time_a = _metric_mean(benchmark_a, config, "time_seconds")
        time_b = _metric_mean(benchmark_b, config, "time_seconds")
        tokens_a = _metric_mean(benchmark_a, config, "tokens")
        tokens_b = _metric_mean(benchmark_b, config, "tokens")
        rows.append(
            {
                "configuration": config,
                "pass_rate_a": pass_a,
                "pass_rate_b": pass_b,
                "pass_rate_delta": (pass_b - pass_a) if pass_a is not None and pass_b is not None else None,
                "full_pass_a": stats_a.get("full_pass_rate"),
                "full_pass_b": stats_b.get("full_pass_rate"),
                "pass_at_k_a": stats_a.get("pass_at_k"),
                "pass_at_k_b": stats_b.get("pass_at_k"),
                "time_delta": (time_b - time_a) if time_a is not None and time_b is not None else None,
                "tokens_delta": (tokens_b - tokens_a) if tokens_a is not None and tokens_b is not None else None,
                "cost_delta": _format_cost_delta(stats_a, stats_b),
            }
        )
    return rows


REPORT_COLUMNS = [
    "Configuration",
    "Pass Rate",
    "pass^k [95% CI]",
    "Time med/p90 (s)",
    "Tokens med/p90",
    "Skipped",
    "Cost med/p90 (USD)",
]

PAIRED_COMPARISON_COLUMNS = [
    "Metric",
    "with_skill",
    "without_skill",
    "Delta (with - without)",
]


def _fmt_signed_usd(value: float) -> str:
    sign = "+" if value >= 0 else "-"
    return f"{sign}${abs(value):.4f}"


def _paired_comparison_tables(
    benchmark: dict, summary: dict | None = None
) -> list[tuple[str, list[tuple[str, str, str, str]]]]:
    """Build side-by-side (with_skill vs without_skill) comparison tables per agent.

    Separates assertion-level pass rate from full-case pass^k, and separates
    mean (used for headline deltas) from median/p90 so readers never confuse
    estimands.
    """
    run_summary = benchmark.get("run_summary") or {}
    agents: list[str] = []
    for key in run_summary:
        if key.endswith("_with_skill"):
            agent = key[: -len("_with_skill")]
            if f"{agent}_without_skill" in run_summary and agent not in agents:
                agents.append(agent)

    tables: list[tuple[str, list[tuple[str, str, str, str]]]] = []
    deltas = benchmark.get("deltas") or {}
    paired_map = benchmark.get("paired") or {}
    trigger_map = (summary or {}).get("trigger_rate") or {}

    for agent in agents:
        w = run_summary[f"{agent}_with_skill"]
        wo = run_summary[f"{agent}_without_skill"]
        delta = deltas.get(agent) or {}
        paired = paired_map.get(agent) or {}

        w_pr = (w.get("pass_rate") or {}).get("mean", 0.0)
        wo_pr = (wo.get("pass_rate") or {}).get("mean", 0.0)
        d_pr = delta.get("pass_rate", w_pr - wo_pr)
        pr_delta_str = f"{d_pr:+.1%}"
        if paired.get("mean_case_delta") is not None:
            pr_delta_str += f" (W{paired.get('wins', 0)}/L{paired.get('losses', 0)}/T{paired.get('ties', 0)})"

        w_hat = w.get("pass_hat_k", w.get("full_pass_rate", 0.0))
        wo_hat = wo.get("pass_hat_k", wo.get("full_pass_rate", 0.0))
        w_cases = w.get("cases")
        wo_cases = wo.get("cases")
        w_inc = w.get("incomplete_cases", 0)
        wo_inc = wo.get("incomplete_cases", 0)
        w_n = (w_cases - w_inc) if isinstance(w_cases, int) else None
        wo_n = (wo_cases - wo_inc) if isinstance(wo_cases, int) else None
        w_hat_str = f"{w_hat:.0%} ({round(w_hat * w_n)}/{w_n})" if w_n else f"{w_hat:.0%}"
        wo_hat_str = f"{wo_hat:.0%} ({round(wo_hat * wo_n)}/{wo_n})" if wo_n else f"{wo_hat:.0%}"

        w_t = w.get("time_seconds") or {}
        wo_t = wo.get("time_seconds") or {}
        w_t_mean, wo_t_mean = w_t.get("mean", 0.0), wo_t.get("mean", 0.0)
        w_t_med, wo_t_med = w_t.get("median", 0.0), wo_t.get("median", 0.0)
        w_t_p90, wo_t_p90 = w_t.get("p90", 0.0), wo_t.get("p90", 0.0)

        w_tok = w.get("tokens") or {}
        wo_tok = wo.get("tokens") or {}
        w_tok_mean, wo_tok_mean = w_tok.get("mean", 0.0), wo_tok.get("mean", 0.0)
        w_tok_med, wo_tok_med = w_tok.get("median", 0.0), wo_tok.get("median", 0.0)
        w_tok_p90, wo_tok_p90 = w_tok.get("p90", 0.0), wo_tok.get("p90", 0.0)

        rows: list[tuple[str, str, str, str]] = [
            ("Assertion pass rate (mean)", f"{w_pr:.1%}", f"{wo_pr:.1%}", pr_delta_str),
            (f"Full case pass (pass^{w.get('k', 1)})", w_hat_str, wo_hat_str, f"{w_hat - wo_hat:+.1%}"),
            (
                "Duration — mean",
                f"{w_t_mean:.1f}s",
                f"{wo_t_mean:.1f}s",
                f"{delta.get('time_seconds', w_t_mean - wo_t_mean):+.1f}s",
            ),
            (
                "Duration — med / p90",
                f"{w_t_med:.1f}s / {w_t_p90:.1f}s",
                f"{wo_t_med:.1f}s / {wo_t_p90:.1f}s",
                f"{w_t_med - wo_t_med:+.1f}s / {w_t_p90 - wo_t_p90:+.1f}s",
            ),
            (
                "Tokens — mean",
                f"{w_tok_mean:,.0f}",
                f"{wo_tok_mean:,.0f}",
                f"{delta.get('tokens', w_tok_mean - wo_tok_mean):+,.0f}",
            ),
            (
                "Tokens — med / p90",
                f"{w_tok_med:,.0f} / {w_tok_p90:,.0f}",
                f"{wo_tok_med:,.0f} / {wo_tok_p90:,.0f}",
                f"{w_tok_med - wo_tok_med:+,.0f} / {w_tok_p90 - wo_tok_p90:+,.0f}",
            ),
        ]

        w_cost = w.get("cost_usd")
        wo_cost = wo.get("cost_usd")
        if w_cost and wo_cost:
            w_cm, wo_cm = w_cost.get("mean", 0.0), wo_cost.get("mean", 0.0)
            w_cmed, wo_cmed = w_cost.get("median", 0.0), wo_cost.get("median", 0.0)
            w_cp90, wo_cp90 = w_cost.get("p90", 0.0), wo_cost.get("p90", 0.0)
            d_cost = delta.get("cost_usd")
            rows.append(
                (
                    "Cost — mean (USD)",
                    f"${w_cm:.4f}",
                    f"${wo_cm:.4f}",
                    _fmt_signed_usd(d_cost if d_cost is not None else (w_cm - wo_cm)),
                )
            )
            rows.append(
                (
                    "Cost — med / p90 (USD)",
                    f"${w_cmed:.4f} / ${w_cp90:.4f}",
                    f"${wo_cmed:.4f} / ${wo_cp90:.4f}",
                    f"{_fmt_signed_usd(w_cmed - wo_cmed)} / {_fmt_signed_usd(w_cp90 - wo_cp90)}",
                )
            )
        else:
            rows.append(("Cost — mean (USD)", "n/a", "n/a", "n/a"))

        w_skip = int(w.get("skipped_assertions", 0))
        wo_skip = int(wo.get("skipped_assertions", 0))
        rows.append(("Skipped assertions", str(w_skip), str(wo_skip), f"{w_skip - wo_skip:+d}"))

        trig = trigger_map.get(f"{agent}_with_skill")
        if trig:
            pos = trig.get("positive") or {}
            neg = trig.get("negative") or {}
            pos_str = f"{pos.get('invoked', 0)}/{pos.get('known', 0)} pos"
            neg_str = f"{neg.get('invoked', 0)}/{neg.get('known', 0)} neg"
            rows.append(("Skill trigger (with_skill)", f"{pos_str}, {neg_str}", "n/a", "—"))

        tables.append((agent, rows))

    return tables


def _run_all_manifest_iteration(path: Path) -> int:
    prefix = "run-all-iteration-"
    if not path.name.startswith(prefix) or path.suffix != ".json":
        return -1
    try:
        return int(path.stem[len(prefix) :])
    except ValueError:
        return -1


def _load_run_all_manifest(workspace: Path, iteration: Optional[int]) -> tuple[Path, dict]:
    if iteration is not None:
        manifest_path = workspace / f"run-all-iteration-{iteration}.json"
        if not manifest_path.exists():
            console.print(f"[red]No run-all manifest found: {manifest_path}[/red]")
            raise typer.Exit(1)
    else:
        candidates = sorted(
            (path for path in workspace.glob("run-all-iteration-*.json") if _run_all_manifest_iteration(path) >= 0),
            key=_run_all_manifest_iteration,
        )
        if not candidates:
            console.print(f"[red]No run-all manifests found under {workspace}[/red]")
            raise typer.Exit(1)
        manifest_path = candidates[-1]

    try:
        return manifest_path, json.loads(manifest_path.read_text())
    except (json.JSONDecodeError, OSError) as e:
        console.print(f"[red]Could not read {manifest_path}: {e}[/red]")
        raise typer.Exit(1) from e


def _format_pass_rate(rate) -> str:
    if rate is None:
        return "n/a"
    try:
        return f"{float(rate):.0%}"
    except (TypeError, ValueError):
        return str(rate)


def _format_pass_rates(pass_rates: dict) -> str:
    if not pass_rates:
        return "n/a"
    return ", ".join(f"{config}={_format_pass_rate(rate)}" for config, rate in sorted(pass_rates.items()))


def _format_duration_seconds(value) -> str:
    try:
        return f"{float(value):.1f}s"
    except (TypeError, ValueError):
        return "n/a"


def _format_token_total(tokens: dict) -> str:
    total = (tokens or {}).get("total")
    if total is None:
        return "n/a"
    try:
        return f"{int(total):,}"
    except (TypeError, ValueError):
        return str(total)


def _format_cost_total(cost: dict) -> str:
    cost = cost or {}
    total = cost.get("total_usd")
    if total is None:
        if cost.get("runs_total"):
            return "unavailable"
        return "n/a"
    try:
        return f"${float(total):.4f}"
    except (TypeError, ValueError):
        return str(total)


def _run_all_rows(manifest: dict, failures_only: bool = False) -> list[dict]:
    rows: list[dict] = []
    # Planned-run arithmetic (Phase 1 item 12): units stay explicit so the
    # report never mixes cases with runs in one column.
    agent_count = len(manifest.get("agents") or []) or 1
    runs_per_case = int(manifest.get("runs") or 1)
    arms = 2 if manifest.get("baseline", True) else 1
    for suite in manifest.get("suites", []):
        summary = suite.get("summary") or {}
        status = suite.get("status", "unknown")
        failed = summary.get("runs_failed_grading", 0) or 0
        errors_value = summary.get("errors", 0)
        errors = len(errors_value) if isinstance(errors_value, list) else int(errors_value or 0)
        if not errors and suite.get("error"):
            errors = 1
        skipped_value = summary.get("skipped_runs", 0)
        skipped = len(skipped_value) if isinstance(skipped_value, list) else int(skipped_value or 0)
        completed = int(summary.get("runs_completed", 0) or 0)
        planned_cases = int(
            suite.get("planned_cases") or summary.get("planned_cases") or len(summary.get("eval_ids") or []) or 0
        )
        planned_runs = planned_cases * agent_count * runs_per_case * arms
        # Plan-only manifests never attempted anything: incomplete stays 0.
        executed = not manifest.get("plan_only") and status != "planned"
        incomplete = max(planned_runs - completed - errors - skipped, 0) if planned_runs and executed else 0
        if failures_only and status in ("ok", "skipped") and not failed and not errors:
            continue
        rows.append(
            {
                "skill": suite.get("skill", ""),
                "status": status,
                "cases": planned_cases,
                # Legacy manifests carry no planned count; fall back to
                # completed so the column is not silently zero.
                "planned": planned_runs or planned_cases or completed,
                "completed": completed,
                "failed": failed,
                "errors": errors,
                "incomplete": incomplete,
                "skipped": skipped,
                "duration": _format_duration_seconds(summary.get("duration_seconds")),
                "tokens": _format_token_total(summary.get("tokens") or {}),
                "cost": _format_cost_total(summary.get("cost") or {}),
                "pass_rates": _format_pass_rates(summary.get("pass_rates") or {}),
                "iteration_dir": suite.get("iteration_dir", ""),
                "reason": suite.get("reason") or suite.get("error") or "",
                "failed_runs": summary.get("failed_runs") or [],
            }
        )
    return rows


def _run_all_summary_line(manifest: dict) -> str:
    clean = manifest.get("clean")
    clean_text = "yes" if clean is True else "no" if clean is False else "unknown"
    plan_text = ""
    if manifest.get("plan_only"):
        plan_text = (
            f", planned_suites={manifest.get('planned_suites', 0)}, planned_cases={manifest.get('planned_cases', 0)}"
        )
    return (
        f"iteration {manifest.get('iteration', 'unknown')}: clean={clean_text}, "
        f"suites={len(manifest.get('suites', []))}, skipped={manifest.get('skipped', 0)}, "
        f"suite_failures={manifest.get('failures', 0)}, "
        f"assertion_failed_suites={manifest.get('suites_failed_grading', 0)}, "
        f"assertion_failed_runs={manifest.get('runs_failed_grading', 0)}, "
        f"duration={_format_duration_seconds(manifest.get('duration_seconds'))}"
        f"{plan_text}"
    )


def _run_all_row_failed(row: dict) -> bool:
    """True when a run-all row counts as a failure for filtering purposes.

    Mirrors the CLI `--failures-only` predicate: failed runs, errors, or a
    failed/error status. Skipped-only rows (a reason, no failures) are False.
    """
    if row.get("failed_runs"):
        return True
    for key in ("failed", "errors"):
        try:
            if int(row.get(key) or 0) > 0:
                return True
        except (TypeError, ValueError):
            continue
    return str(row.get("status", "")).lower() in {"failed", "error"}


def _warn_schema_version(data: dict, label: str) -> None:
    """Warn-only reader for stamped artifacts (missing = v0 legacy)."""
    version = data.get("schema_version") if isinstance(data, dict) else None
    if isinstance(version, int) and version > 1:
        console.print(
            f"[yellow]Warning: {label} schema_version={version} is newer than this build understands (1); "
            "fields may be ignored.[/yellow]"
        )


def _load_run_all_manifest_file(manifest_path: Path) -> dict:
    if not manifest_path.exists():
        console.print(f"[red]Run-all manifest not found: {manifest_path}[/red]")
        raise typer.Exit(1)
    try:
        data = json.loads(manifest_path.read_text())
    except (json.JSONDecodeError, OSError) as e:
        console.print(f"[red]Could not read {manifest_path}: {e}[/red]")
        raise typer.Exit(1) from e
    _warn_schema_version(data, "run-all manifest")
    return data


def _portfolio_rows(root: Path, workspace: Optional[Path]) -> list[dict]:
    suites = _discover_eval_suites(root)
    skills = _discover_skills(root)
    rows = []
    pairs = sorted(
        _skill_eval_pairs(root, suites, skills),
        key=lambda item: (item.get("skill") or "", item["skill_dir"]),
    )
    for pair in pairs:
        skill_dir = root / pair["skill_dir"]
        skill_size = None
        skill_size_error = None
        if (skill_dir / "SKILL.md").exists():
            try:
                skill_size = SkillInstaller(skill_dir).size_metrics()
            except (ValueError, OSError) as e:
                # e.g. a skill file linking outside the skill root: report
                # it on the row instead of crashing the portfolio listing.
                skill_size_error = str(e)
        row = {
            **pair,
            "eval_status": "missing" if not pair.get("evals_path") else "unknown",
            "eval_cases": None,
            "assertions": None,
            "deterministic_assertions": None,
            "llm_assertions": None,
            "side_effect_counts": {},
            "strict_warnings": [],
            "validation_error": None,
            "skill_size": skill_size,
            "skill_size_error": skill_size_error,
            "latest_run": _latest_portfolio_run(workspace, pair.get("skill")) if workspace else None,
            "pass_rates": {},
        }
        if pair.get("evals_path"):
            try:
                _, report = load_and_validate_suite(root / pair["evals_path"])
                row.update(
                    {
                        "eval_status": "valid",
                        "eval_cases": report.selected_eval_count,
                        "assertions": report.total_assertions,
                        "deterministic_assertions": len(report.deterministic_assertions),
                        "llm_assertions": len(report.llm_assertions),
                        "side_effect_counts": report.side_effect_counts,
                        "strict_warnings": list(report.strict_warnings),
                    }
                )
            except EvalSuiteValidationError as e:
                row["eval_status"] = "invalid"
                row["validation_error"] = str(e)
        if row["latest_run"]:
            row["pass_rates"] = row["latest_run"].get("pass_rates") or {}
        row["next"] = _portfolio_next(row)
        rows.append(row)
    return rows


def _latest_portfolio_run(workspace: Optional[Path], skill: str | None) -> dict | None:
    if not workspace or not skill:
        return None
    skill_workspace = workspace / f"{skill}-workspace"
    if not skill_workspace.exists():
        return None
    iteration_dirs = sorted(
        (path for path in skill_workspace.glob("iteration-*") if path.is_dir()),
        key=lambda path: _iteration_suffix(path),
    )
    if not iteration_dirs:
        return None
    latest = iteration_dirs[-1]
    summary = load_summary(latest) or build_summary_from_artifacts(latest) or {}
    return {
        "iteration": _iteration_suffix(latest),
        "path": str(latest),
        "runs_completed": summary.get("runs_completed", 0),
        "runs_failed_grading": summary.get("runs_failed_grading", 0),
        "errors": len(summary.get("errors") or []),
        "flaky_count": ((summary.get("stability") or {}).get("flaky_count") or 0),
        "pass_rates": summary.get("pass_rates") or {},
        "tokens": summary.get("tokens") or {},
        "cost": summary.get("cost") or {},
    }


def _iteration_suffix(path: Path) -> int:
    try:
        return int(path.name.rsplit("-", 1)[1])
    except (IndexError, ValueError):
        return -1


def _portfolio_next(row: dict) -> str:
    if row["status"] == "missing-evals":
        return "Add evals"
    if row["status"] == "problem":
        return "Fix skill/eval pairing"
    if row["eval_status"] == "invalid":
        return "Fix eval validation"
    if not row.get("eval_cases"):
        return "Add eval cases"
    if row.get("strict_warnings"):
        return "Tighten assertions"
    latest = row.get("latest_run")
    if not latest:
        return "Run evals"
    if latest.get("errors") or latest.get("runs_failed_grading"):
        return "Debug failures"
    if latest.get("flaky_count"):
        return "Investigate flakes"
    if (row.get("llm_assertions") or 0) > (row.get("deterministic_assertions") or 0):
        return "Add deterministic checks"
    return "Keep watching"


def _format_count_map(counts: dict | None) -> str:
    if not counts:
        return "-"
    return ", ".join(f"{key}={value}" for key, value in sorted(counts.items()))


def _format_skill_size(size: dict | None) -> str:
    if not size:
        return "-"
    return f"{size.get('words', 0)}w/{size.get('files', 0)}f"


def _format_portfolio_latest(latest: dict | None) -> str:
    if not latest:
        return "-"
    parts = [f"it-{latest.get('iteration')}", f"{latest.get('runs_completed', 0)} runs"]
    if latest.get("runs_failed_grading"):
        parts.append(f"{latest['runs_failed_grading']} failed")
    if latest.get("errors"):
        parts.append(f"{latest['errors']} errors")
    if latest.get("flaky_count"):
        parts.append(f"{latest['flaky_count']} flaky")
    return ", ".join(parts)
