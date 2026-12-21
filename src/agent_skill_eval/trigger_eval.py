"""Skill trigger / discovery evaluation across positive, near-miss, and negative prompts.

Measures precision and recall with 95% Wilson confidence intervals and tracks
``unknown`` trigger telemetry explicitly (never coercing unknown to false).
"""

from __future__ import annotations

import json
import math
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from agent_skill_eval.atomic import write_json_atomic, write_text_atomic
from agent_skill_eval.harnesses import detect_skill_invocation, get_harness
from agent_skill_eval.models import AgentType
from agent_skill_eval.skills import SkillInstaller
from agent_skill_eval.workspace import WorkspaceManager

TriggerCategory = Literal["explicit", "implicit", "near-miss", "negative"]


class TriggerCase(BaseModel):
    id: str
    prompt: str
    should_trigger: bool
    category: TriggerCategory = "implicit"
    notes: str = ""


class TriggerSuite(BaseModel):
    skill_name: str = ""
    cases: list[TriggerCase] = Field(default_factory=list)


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float | None, float | None]:
    """95% Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        return None, None
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return round(max(0.0, center - margin), 4), round(min(1.0, center + margin), 4)


def load_trigger_cases(path: Path) -> list[TriggerCase]:
    """Return the parsed list of trigger cases from ``path``."""
    return load_trigger_suite(path).cases


def load_trigger_suite(path: Path) -> TriggerSuite:
    """Load a trigger-eval suite from JSON (object or list) or JSONL."""
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        raise ValueError(f"Trigger suite file is empty: {path}")
    if path.suffix.lower() == ".jsonl" or ("\n" in raw and raw.startswith("{") and not raw.endswith("}")):
        cases = [TriggerCase.model_validate(json.loads(line)) for line in raw.splitlines() if line.strip()]
        return TriggerSuite(cases=cases)
    data = json.loads(raw)
    if isinstance(data, list):
        return TriggerSuite(cases=[TriggerCase.model_validate(item) for item in data])
    if isinstance(data, dict):
        if "cases" in data:
            return TriggerSuite.model_validate(data)
        if "evals" in data:
            # Allow running trigger-eval directly against an existing evals.json!
            cases = [
                TriggerCase(
                    id=str(item["id"]),
                    prompt=str(item["prompt"]),
                    should_trigger=bool(item.get("should_trigger", True)),
                    category=("negative" if not item.get("should_trigger", True) else "implicit"),
                )
                for item in data["evals"]
            ]
            return TriggerSuite(skill_name=str(data.get("skill_name", "")), cases=cases)
    raise ValueError(f"Unrecognized trigger suite format in {path}")


def compute_trigger_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute confusion matrix, unknown count, precision/recall + Wilson CIs, and F1."""
    tp = fp = tn = fn = unknown = errors = 0
    for rec in records:
        if rec.get("error"):
            errors += 1
            continue
        triggered = rec.get("triggered")
        if triggered is None:
            unknown += 1
            continue
        expected = bool(rec["should_trigger"])
        if expected and triggered:
            tp += 1
        elif not expected and triggered:
            fp += 1
        elif not expected and not triggered:
            tn += 1
        else:
            fn += 1

    precision = round(tp / (tp + fp), 4) if (tp + fp) > 0 else None
    recall = round(tp / (tp + fn), 4) if (tp + fn) > 0 else None
    f1 = (
        round(2 * precision * recall / (precision + recall), 4)
        if (precision is not None and recall is not None and (precision + recall) > 0)
        else None
    )
    prec_lo, prec_hi = wilson_interval(tp, tp + fp)
    rec_lo, rec_hi = wilson_interval(tp, tp + fn)

    return {
        "total": len(records),
        "known": tp + fp + tn + fn,
        "unknown": unknown,
        "errors": errors,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": precision,
        "precision_ci95": [prec_lo, prec_hi] if prec_lo is not None else None,
        "recall": recall,
        "recall_ci95": [rec_lo, rec_hi] if rec_lo is not None else None,
        "f1": f1,
    }


def run_trigger_eval(
    *,
    skill_path: Path,
    prompts_path: Path,
    out_dir: Path,
    agent: AgentType = AgentType.OPENCODE,
    model: str | None = None,
    base_url: str | None = None,
    timeout: int | None = 120,
    concurrency: int = 2,
    allow_external_skill_links: bool = False,
) -> dict[str, Any]:
    """Execute a trigger-eval suite using lightweight isolated workspaces."""
    installer = SkillInstaller(skill_path, allow_external_skill_links=allow_external_skill_links)
    suite = load_trigger_suite(prompts_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    scratch_root = Path(tempfile.mkdtemp(prefix="ase-trigger-eval-"))

    def _run_one(case: TriggerCase) -> dict[str, Any]:
        case_out = out_dir / "cases" / case.id
        case_out.mkdir(parents=True, exist_ok=True)
        ws_mgr = WorkspaceManager(scratch_root)
        ws = ws_mgr.create_workspace(f"trig-{case.id}")
        try:
            installed = installer.install(ws, agent)
            installed_paths = [installed]
            ws_mgr.exclude_paths(ws, installed_paths)
            harness = get_harness(
                agent,
                ws,
                model=model,
                base_url=base_url,
                timeout=timeout,
                max_retries=0,
            )
            _output, timing, stdout, stderr = harness.run(case.prompt, case_out)
            triggered, evidence = detect_skill_invocation(
                agent,
                stdout,
                stderr,
                installer.skill_name,
                installed_paths,
            )
            return {
                "id": case.id,
                "category": case.category,
                "should_trigger": case.should_trigger,
                "triggered": triggered,
                "evidence": evidence,
                "exit_code": timing.exit_code,
                "duration_ms": timing.duration_ms,
                "error": None if timing.exit_code == 0 else f"exit_code={timing.exit_code}",
            }
        except Exception as exc:
            return {
                "id": case.id,
                "category": case.category,
                "should_trigger": case.should_trigger,
                "triggered": None,
                "exit_code": None,
                "duration_ms": 0,
                "error": f"{type(exc).__name__}: {exc}",
            }
        finally:
            shutil.rmtree(ws, ignore_errors=True)

    try:
        workers = max(1, min(concurrency, len(suite.cases) or 1))
        if workers == 1:
            records = [_run_one(case) for case in suite.cases]
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                records = list(pool.map(_run_one, suite.cases))
    finally:
        shutil.rmtree(scratch_root, ignore_errors=True)

    metrics = compute_trigger_metrics(records)
    report: dict[str, Any] = {
        "skill_name": installer.skill_name,
        "skill_hash": installer.content_hash(),
        "agent": agent.value,
        "model": model,
        "metrics": metrics,
        "cases": records,
    }
    write_json_atomic(out_dir / "trigger-eval.json", report)
    write_text_atomic(out_dir / "trigger-eval.md", render_trigger_eval_markdown(report))
    return report


def render_trigger_eval_markdown(report: dict[str, Any]) -> str:
    m = report["metrics"]

    def _fmt(val: float | None, ci: list[float] | None = None) -> str:
        if val is None:
            return "n/a"
        base = f"{val:.1%}"
        if ci and len(ci) == 2 and ci[0] is not None and ci[1] is not None:
            return f"{base} (95% CI {ci[0]:.1%}–{ci[1]:.1%})"
        return base

    lines = [
        f"# Trigger Evaluation — {report['skill_name']} ({report['agent']})",
        "",
        f"- Precision: **{_fmt(m['precision'], m['precision_ci95'])}**",
        f"- Recall: **{_fmt(m['recall'], m['recall_ci95'])}**",
        f"- F1: **{_fmt(m['f1'])}**",
        (
            f"- Confusion: TP={m['tp']}, FP={m['fp']}, TN={m['tn']}, "
            f"FN={m['fn']}, Unknown={m['unknown']}, Errors={m['errors']}"
        ),
        "",
        "| Case | Category | Expected | Triggered | Status |",
        "| --- | --- | --- | --- | --- |",
    ]
    for c in report["cases"]:
        if c.get("error"):
            status = f"error ({c['error']})"
        elif c["triggered"] is None:
            status = "unknown"
        elif bool(c["triggered"]) == bool(c["should_trigger"]):
            status = "ok"
        else:
            status = "FP" if c["triggered"] else "FN"
        lines.append(f"| `{c['id']}` | {c['category']} | {c['should_trigger']} | {c['triggered']} | {status} |")
    return "\n".join(lines) + "\n"
