"""Failure diagnosis: classify failed/errored eval runs into actionable buckets."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

FAILURE_BUCKETS = (
    "infra_error",
    "skill_regression",
    "missing_trigger",
    "false_trigger",
    "verifier_failure",
    "rubric_failure",
    "grader_skipped",
)


def _read_json_safe(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _collect_run_dirs(iteration_dir: Path) -> list[Path]:
    run_dirs: list[Path] = []
    markers = ("grading.json", "run_meta.json", "error.json", "timing.json")
    for eval_dir in sorted(iteration_dir.glob("eval-*")):
        if not eval_dir.is_dir():
            continue
        for agent_dir in sorted(eval_dir.iterdir()):
            if not agent_dir.is_dir():
                continue
            for arm_dir in sorted(agent_dir.iterdir()):
                if not arm_dir.is_dir():
                    continue
                if any((arm_dir / marker).is_file() for marker in markers):
                    run_dirs.append(arm_dir)
                else:
                    for run_dir in sorted(arm_dir.glob("run-*")):
                        if run_dir.is_dir():
                            run_dirs.append(run_dir)
    return run_dirs


def _infer_run_identity(run_dir: Path, meta: dict[str, Any]) -> tuple[str, str, bool]:
    parts = run_dir.parts
    if run_dir.name.startswith("run-") and len(parts) >= 4:
        arm_name, agent_name, eval_dirname = parts[-2], parts[-3], parts[-4]
    elif len(parts) >= 3:
        arm_name, agent_name, eval_dirname = parts[-1], parts[-2], parts[-3]
    else:
        arm_name, agent_name, eval_dirname = "with_skill", "unknown", run_dir.name
    default_eval_id = eval_dirname[len("eval-") :] if eval_dirname.startswith("eval-") else eval_dirname
    default_with_skill = arm_name != "without_skill"
    eval_id = str(meta.get("eval_id") or default_eval_id)
    agent = str(meta.get("agent") or agent_name)
    with_skill = bool(meta["with_skill"]) if "with_skill" in meta else default_with_skill
    return eval_id, agent, with_skill


def _classify_run(
    *,
    meta: dict[str, Any],
    error: dict[str, Any] | None,
    grading: dict[str, Any] | None,
    timing: dict[str, Any] | None,
    case_meta: dict[str, Any],
    with_skill: bool,
    baseline_passed: bool | None,
) -> dict[str, Any] | None:
    """Return a failure record with primary bucket, or None if the run passed cleanly."""
    error_text = (error or {}).get("error") or meta.get("error") or (timing or {}).get("error")
    exit_code = (timing or {}).get("exit_code")
    timed_out = bool((timing or {}).get("timed_out"))
    if error_text or timed_out or (isinstance(exit_code, int) and exit_code != 0):
        return {
            "bucket": "infra_error",
            "reason": str(error_text or ("agent timed out" if timed_out else f"agent exited with code {exit_code}")),
            "failed_assertions": [],
        }

    if grading is None:
        return {
            "bucket": "infra_error",
            "reason": "missing grading.json for completed run",
            "failed_assertions": [],
        }

    results = grading.get("expectations") or grading.get("assertion_results") or []
    failed = [r for r in results if not r.get("passed") and not r.get("skipped")]
    skipped = [r for r in results if r.get("skipped")]

    should_trigger = bool(meta.get("should_trigger", case_meta.get("should_trigger", True)))
    triggered = meta["skill_invoked"] if "skill_invoked" in meta else meta.get("skill_triggered")

    if not failed:
        if skipped:
            return {
                "bucket": "grader_skipped",
                "reason": f"{len(skipped)} assertion(s) were skipped by the grader",
                "failed_assertions": [str(r.get("text") or r.get("assertion_id") or "") for r in skipped],
            }
        if with_skill and not should_trigger and triggered is True:
            return {
                "bucket": "false_trigger",
                "reason": "negative control triggered skill even though assertions passed",
                "failed_assertions": [],
            }
        if with_skill and should_trigger and triggered is False:
            return {
                "bucket": "missing_trigger",
                "reason": "skill was not detected as invoked on a should_trigger=true case",
                "failed_assertions": [],
            }
        return None

    failed_texts = [str(r.get("text") or r.get("assertion_id") or "") for r in failed]

    if with_skill and baseline_passed is True:
        bucket = "skill_regression"
        reason = "passed without skill but failed with skill"
    elif (
        with_skill
        and not should_trigger
        and (
            triggered is True
            or any(
                any(
                    tok in str(r.get("grader") or r.get("method") or r.get("text") or "").lower()
                    for tok in (
                        "not_exists",
                        "not_ran",
                        "no_new",
                        "no_push",
                        "no_pr",
                        "not created",
                        "not executed",
                        "no branch",
                    )
                )
                for r in failed
            )
        )
    ):
        bucket = "false_trigger"
        reason = "negative control triggered skill or produced forbidden side effects"
    elif with_skill and should_trigger and triggered is False:
        bucket = "missing_trigger"
        reason = "skill was not detected as invoked on a should_trigger=true case"
    else:
        methods = {str(r.get("grader") or r.get("method") or "") for r in failed}
        llm_only = bool(methods) and methods <= {"llm", "llm-judge"}
        if llm_only:
            bucket = "rubric_failure"
            reason = f"{len(failed)} LLM rubric assertion(s) failed"
        else:
            bucket = "verifier_failure"
            reason = f"{len(failed)} deterministic/verifier assertion(s) failed ({', '.join(sorted(methods))})"

    return {
        "bucket": bucket,
        "reason": reason,
        "failed_assertions": failed_texts,
    }


def diagnose_iteration(iteration_dir: Path) -> dict[str, Any]:
    """Analyze an iteration directory and group failures into actionable buckets."""
    evals_meta = _read_json_safe(iteration_dir / "evals_meta.json") or {}
    case_lookup = {str(item.get("id")): item for item in (evals_meta.get("evals") or []) if isinstance(item, dict)}

    run_records: list[
        tuple[Path, dict[str, Any], dict[str, Any] | None, dict[str, Any] | None, dict[str, Any] | None]
    ] = []
    baseline_pass_map: dict[tuple[str, str], bool] = {}

    for run_dir in _collect_run_dirs(iteration_dir):
        meta = _read_json_safe(run_dir / "run_meta.json") or {}
        error = _read_json_safe(run_dir / "error.json")
        grading = _read_json_safe(run_dir / "grading.json")
        timing = _read_json_safe(run_dir / "timing.json")
        run_records.append((run_dir, meta, error, grading, timing))

        eval_id, agent, with_skill = _infer_run_identity(run_dir, meta)
        if not with_skill and grading is not None:
            summary = grading.get("summary") or {}
            if eval_id and agent and summary.get("total", 0) > 0:
                passed = summary.get("failed", 0) == 0 and summary.get("skipped", 0) == 0
                prev = baseline_pass_map.get((eval_id, agent))
                baseline_pass_map[(eval_id, agent)] = passed if prev is None else (prev and passed)

    items: list[dict[str, Any]] = []
    bucket_counts: Counter[str] = Counter()
    total_runs = len(run_records)
    passed_runs = 0

    for run_dir, meta, error, grading, timing in run_records:
        eval_id, agent, with_skill = _infer_run_identity(run_dir, meta)
        case_meta = case_lookup.get(eval_id, {})
        baseline_passed = baseline_pass_map.get((eval_id, agent)) if with_skill else None

        finding = _classify_run(
            meta=meta,
            error=error,
            grading=grading,
            timing=timing,
            case_meta=case_meta,
            with_skill=with_skill,
            baseline_passed=baseline_passed,
        )
        if finding is None:
            passed_runs += 1
            continue
        bucket = finding["bucket"]
        bucket_counts[bucket] += 1
        items.append(
            {
                "eval_id": eval_id,
                "agent": agent,
                "with_skill": with_skill,
                "run_index": meta.get("run_index", 1),
                "bucket": bucket,
                "reason": finding["reason"],
                "failed_assertions": finding["failed_assertions"],
                "run_dir": str(run_dir),
            }
        )

    counts = {bucket: bucket_counts.get(bucket, 0) for bucket in FAILURE_BUCKETS}
    return {
        "iteration_dir": str(iteration_dir),
        "skill_name": evals_meta.get("skill_name", ""),
        "total_runs": total_runs,
        "passed_runs": passed_runs,
        "failed_runs": len(items),
        "bucket_counts": counts,
        "items": items,
    }


def render_diagnosis_markdown(report: dict[str, Any]) -> str:
    """Render a concise Markdown diagnosis summary."""
    lines = [
        f"# Failure Diagnosis — {report.get('skill_name') or Path(report['iteration_dir']).name}",
        "",
        f"- Total runs: **{report['total_runs']}**",
        f"- Passed runs: **{report['passed_runs']}**",
        f"- Failed / errored runs: **{report['failed_runs']}**",
        "",
        "## Failure Buckets",
        "",
        "| Bucket | Count |",
        "| --- | ---: |",
    ]
    for bucket in FAILURE_BUCKETS:
        count = int((report.get("bucket_counts") or {}).get(bucket, 0))
        if count > 0:
            lines.append(f"| `{bucket}` | {count} |")
    if report["failed_runs"] == 0:
        lines.append("| _(none)_ | 0 |")
    else:
        lines.extend(["", "## Details", ""])
        for item in report.get("items") or []:
            arm = "with_skill" if item["with_skill"] else "without_skill"
            lines.append(
                f"- **{item['bucket']}** `{item['eval_id']}` ({item['agent']}, {arm}, r{item['run_index']}): "
                f"{item['reason']}"
            )
            for assertion in item.get("failed_assertions") or []:
                lines.append(f"  - Failed: {assertion}")
    return "\n".join(lines) + "\n"
