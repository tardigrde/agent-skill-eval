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

from agent_skill_eval.analysis import safe_eval_dir
from agent_skill_eval.atomic import write_json_atomic, write_text_atomic
from agent_skill_eval.git_state import safe_git_env
from agent_skill_eval.harnesses import detect_skill_invocation, get_harness
from agent_skill_eval.infra.subprocess import DEFAULT_LOCAL_CMD_TIMEOUT, run_cmd
from agent_skill_eval.models import AgentType
from agent_skill_eval.redaction import credential_values, redact_text
from agent_skill_eval.skills import SkillInstaller
from agent_skill_eval.workspace import WorkspaceManager

TriggerCategory = Literal["explicit", "implicit", "near-miss", "negative"]


class TriggerCase(BaseModel):
    id: str
    prompt: str
    should_trigger: bool
    category: TriggerCategory = "implicit"
    notes: str = ""
    workspace_files: dict[str, str] = Field(default_factory=dict)
    uncommitted_files: dict[str, str] = Field(default_factory=dict)
    staged_files: bool = False
    local_remote: bool = False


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
            # Allow running trigger-eval directly against an existing evals.json,
            # preserving workspace_files / uncommitted_files / local_remote setup.
            cases = [
                TriggerCase(
                    id=str(item["id"]),
                    prompt=str(item["prompt"]),
                    should_trigger=bool(item.get("should_trigger", True)),
                    category=("negative" if not item.get("should_trigger", True) else "implicit"),
                    workspace_files=dict(item.get("workspace_files") or {}),
                    uncommitted_files=dict(item.get("uncommitted_files") or {}),
                    staged_files=bool(item.get("staged_files", False)),
                    local_remote=bool(item.get("local_remote", False)),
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
    if precision is not None and recall is not None:
        f1: float | None = round(2 * precision * recall / (precision + recall), 4) if (precision + recall) > 0 else 0.0
    else:
        f1 = None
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


def _resolve_fixture_map(files: dict[str, str], base_dir: Path) -> dict[str, Path]:
    resolved: dict[str, Path] = {}
    root = base_dir.resolve()
    for dest, rel_src in files.items():
        src = (base_dir / rel_src).resolve()
        if not src.is_relative_to(root):
            raise ValueError(f"Trigger fixture path escapes suite directory: {rel_src}")
        resolved[dest] = src
    return resolved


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
    cases_root = (out_dir / "cases").resolve()
    cases_root.mkdir(parents=True, exist_ok=True)
    scratch_root = Path(tempfile.mkdtemp(prefix="ase-trigger-eval-"))
    prompts_dir = prompts_path.resolve().parent
    secret_values = credential_values()

    seen_slugs: dict[str, int] = {}
    indexed_cases: list[tuple[str, TriggerCase]] = []
    for case in suite.cases:
        slug = safe_eval_dir(case.id)
        count = seen_slugs.get(slug, 0) + 1
        seen_slugs[slug] = count
        unique_slug = slug if count == 1 else f"{slug}-{count}"
        indexed_cases.append((unique_slug, case))

    def _run_one(item: tuple[str, TriggerCase]) -> dict[str, Any]:
        slug, case = item
        case_out = (cases_root / slug).resolve()
        if not case_out.is_relative_to(cases_root):
            raise ValueError(f"Unsafe trigger case path: {case.id!r}")
        case_out.mkdir(parents=True, exist_ok=True)
        ws_mgr = WorkspaceManager(scratch_root)
        fixture_map = _resolve_fixture_map(case.workspace_files, prompts_dir) if case.workspace_files else None
        ws = ws_mgr.create_workspace(f"trig-{slug}", fixture_files=fixture_map, local_remote=case.local_remote)
        try:
            if case.uncommitted_files:
                uncommitted_map = _resolve_fixture_map(case.uncommitted_files, prompts_dir)
                ws_mgr.copy_files(ws, uncommitted_map)
                if case.staged_files:
                    for rel_name in uncommitted_map:
                        run_cmd(
                            ["git", "add", "--", rel_name],
                            cwd=ws,
                            env=safe_git_env(),
                            timeout=DEFAULT_LOCAL_CMD_TIMEOUT,
                            capture_output=True,
                            check=True,
                        )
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
            for log_name in ("stdout.log", "stderr.log"):
                log_path = case_out / log_name
                if log_path.is_file():
                    raw_log = log_path.read_text(encoding="utf-8", errors="replace")
                    redacted_log, changed = redact_text(raw_log, secret_values)
                    if changed:
                        write_text_atomic(log_path, redacted_log)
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
            ws_mgr.cleanup(ws)

    try:
        workers = max(1, min(concurrency, len(indexed_cases) or 1))
        if workers == 1:
            records = [_run_one(item) for item in indexed_cases]
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                records = list(pool.map(_run_one, indexed_cases))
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
