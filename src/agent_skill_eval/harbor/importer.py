"""Import Harbor job directories into the native artifact layout."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from agent_skill_eval.analysis import safe_eval_dir
from agent_skill_eval.atomic import write_json_atomic, write_text_atomic
from agent_skill_eval.graders import (
    assertion_text,
    build_judge_context,
    classify_assertion,
    grade_assertions,
    resolve_assertion_id,
    summarize_assertion_results,
)
from agent_skill_eval.harbor import harbor_version
from agent_skill_eval.harbor.atif import (
    detect_trigger,
    executed_commands,
    has_trajectory,
    load_trajectory,
    out_of_workspace_access,
    raw_agent_text,
    reasoning_tokens,
    tests_pass_from_trajectory,
)
from agent_skill_eval.harbor.models import HarborExportManifest
from agent_skill_eval.harbor.remote import (
    attribute_remote_changes,
    check_contract,
    check_no_pr_created,
    check_no_push,
    check_pr_created,
    check_pushed,
    missing_remote_result,
    read_workspace_head,
)
from agent_skill_eval.harnesses import _rate
from agent_skill_eval.hooks import apply_post_grade_hooks
from agent_skill_eval.models import (
    AssertionResult,
    BudgetConfig,
    GitStateSnapshot,
    GradingResult,
    RunMeta,
    SideEffectLevel,
    TimingData,
)
from agent_skill_eval.redaction import credential_values, redact_obj, redact_text

HARBOR_AGENT_MAP = {
    "opencode-v2": "opencode",
    "opencode": "opencode",
    "claude-code": "claude-code",
    "codex": "codex",
}


def _json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _ms(start: Optional[str], finish: Optional[str]) -> int:
    if not start or not finish:
        return 0
    try:
        delta = datetime.fromisoformat(finish.replace("Z", "+00:00")) - datetime.fromisoformat(
            start.replace("Z", "+00:00")
        )
    except ValueError:
        return 0
    return max(int(delta.total_seconds() * 1000), 0)


def _artifact_workspace(trial_dir: Path, workdir: str) -> Path:
    relative = workdir.lstrip("/")
    candidates = [
        trial_dir / "artifacts" / relative,
        trial_dir / "artifacts",
        trial_dir / "artifacts" / "app",
    ]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return trial_dir / "artifacts"


def _sanity_error(result: dict[str, Any]) -> Optional[str]:
    exception = result.get("exception_info") or {}
    if exception:
        name = str(exception.get("exception_type") or "Exception")
        return f"{name}: {exception.get('exception_message', '')}".strip()
    if not result.get("reward_valid", False):
        return "Harbor marked the reward invalid"
    if result.get("verifier_result") is None:
        return "Harbor did not produce a verifier reward"
    agent_result = result.get("agent_result") or {}
    reported_output = agent_result.get("n_output_tokens")
    if reported_output is not None and int(reported_output) == 0:
        return "Agent produced 0 output tokens"
    if all(agent_result.get(key) is None for key in ("n_input_tokens", "n_cache_tokens", "n_output_tokens")):
        return "Harbor reported no token telemetry"
    return None


def _timing(result: dict[str, Any], trajectory: Optional[dict[str, Any]]) -> TimingData:
    agent_result = result.get("agent_result") or {}
    input_tokens = agent_result.get("n_input_tokens")
    cached = agent_result.get("n_cache_tokens")
    output_tokens = agent_result.get("n_output_tokens")
    non_cached = None
    if input_tokens is not None:
        non_cached = max(int(input_tokens) - int(cached or 0), 0)
    exception = result.get("exception_info") or {}
    execution = result.get("agent_execution") or {}
    r_tokens = reasoning_tokens(trajectory)
    return TimingData(
        total_tokens=int(input_tokens or 0) + int(output_tokens or 0),
        input_tokens=int(input_tokens or 0),
        output_tokens=int(output_tokens or 0),
        cached_tokens=int(cached or 0),
        non_cached_input_tokens=non_cached,
        reasoning_output_tokens=r_tokens,
        uncached_input_tokens=non_cached,
        cached_input_tokens=int(cached) if cached is not None else None,
        reasoning_tokens=r_tokens,
        cost_usd=agent_result.get("cost_usd"),
        cost_usd_source="harbor" if agent_result.get("cost_usd") is not None else None,
        cost_usd_cli=agent_result.get("cost_usd"),
        duration_ms=_ms(execution.get("started_at"), execution.get("finished_at")),
        exit_code=1 if exception else 0,
        timed_out="Timeout" in str(exception.get("exception_type") or ""),
    )


def _command_kind(assertion: Any) -> Optional[str]:
    """Return the structured type for command-evidence assertions, else None."""
    if isinstance(assertion, dict):
        kind = str(assertion.get("type") or "")
    else:
        kind = str(getattr(assertion, "type", "") or "")
    if kind in {"command_ran", "command_not_ran", "tests_pass"}:
        return kind
    if not kind and isinstance(assertion, str) and classify_assertion(assertion) == "command-ran":
        return "command_ran"
    return None


def _remote_kind(assertion: Any) -> Optional[str]:
    """Return remote assertion kind for host-side grading, else None."""
    if isinstance(assertion, dict):
        kind = str(assertion.get("type") or "")
        if kind in {"no_push", "no_pr_created"}:
            return kind
    elif hasattr(assertion, "type") and getattr(assertion, "type", None) in {"no_push", "no_pr_created"}:
        return str(assertion.type)
    if isinstance(assertion, str):
        kind = classify_assertion(assertion)
        if kind in {"pushed", "pr-created"}:
            return kind
    return None


def _apply_pricing(timing: TimingData, model: str, pricing: Optional[dict[str, dict]]) -> None:
    """Fill a missing cost from --pricing-config. Harbor's own cost wins."""
    if timing.cost_usd is not None or not pricing or model not in pricing:
        return
    entry = pricing[model]
    prompt = _rate(entry, "prompt")
    completion = _rate(entry, "completion")
    if prompt <= 0 and completion <= 0:
        return
    non_cached = timing.non_cached_input_tokens
    if non_cached is None:
        non_cached = max(timing.input_tokens - timing.cached_tokens, 0)
    cache_read = _rate(entry, "input_cache_read") or prompt
    timing.cost_usd = non_cached * prompt + timing.cached_tokens * cache_read + timing.output_tokens * completion
    timing.cost_usd_source = "pricing-config"


def _budget_verdict(grading: GradingResult, violations: list[str], budget: Optional[BudgetConfig]) -> GradingResult:
    """Fail the grading when the budget was exceeded (action != warn)."""
    if not violations or budget is None or budget.action == "warn":
        return grading
    results = list(grading.assertion_results) + [
        AssertionResult(
            assertion_id="synthetic:budget",
            text="The run stayed within its budget",
            passed=False,
            evidence="budget exceeded: " + "; ".join(violations),
            method="budget",
        )
    ]
    return GradingResult(assertion_results=results, summary=summarize_assertion_results(results))


def _deferred_results(
    case: dict[str, Any],
    *,
    workspace: Path,
    agent_output: str,
    output_dir: Path,
    llm_grader: Any,
    trajectory: Optional[dict[str, Any]] = None,
    remote_changes: Optional[dict[str, Any]] = None,
    remote_enabled: bool = False,
    judge_context: Optional[dict[str, Any]] = None,
) -> dict[int, AssertionResult]:
    indices = [int(index) for index in case.get("deferred") or []]
    assertions = case.get("assertions") or []
    results: dict[int, AssertionResult] = {}
    batch_indices: list[int] = []
    batch_specs: list[Any] = []

    for index in indices:
        if not 0 <= index < len(assertions):
            continue
        spec = assertions[index]
        aid = resolve_assertion_id(spec, index)
        remote_kind = _remote_kind(spec)
        if remote_kind is not None:
            text = assertion_text(spec)
            should_trigger = bool(case.get("should_trigger", True))
            if not remote_enabled or remote_changes is None:
                res = missing_remote_result(text, assertion_id=aid)
            elif remote_kind == "pushed":
                res = check_pushed(text, remote_changes, should_trigger, read_workspace_head(workspace))
            elif remote_kind == "pr-created":
                res = check_pr_created(text, remote_changes, should_trigger)
            elif remote_kind == "no_push":
                res = check_no_push(text, remote_changes)
            else:
                res = check_no_pr_created(text, remote_changes)
            res.assertion_id = aid
            results[index] = res
            continue
        kind = _command_kind(spec)
        if kind is not None:
            # Command evidence comes from ATIF only. Without it the result is
            # unknown, never a vacuous pass (command_not_ran) or a guess.
            text = assertion_text(spec)
            if not has_trajectory(trajectory):
                results[index] = AssertionResult(
                    assertion_id=aid,
                    text=text,
                    passed=False,
                    evidence="No ATIF trajectory; command evidence is unavailable",
                    method="deferred",
                    skipped=True,
                )
                continue
            if kind == "tests_pass":
                command = spec.get("command") if isinstance(spec, dict) else getattr(spec, "command", None)
                passed, evidence = tests_pass_from_trajectory(trajectory, command)
                results[index] = AssertionResult(
                    assertion_id=aid,
                    text=text,
                    passed=passed,
                    evidence=evidence,
                    method="structured:tests_pass",
                )
                continue
        batch_indices.append(index)
        batch_specs.append(spec)

    if batch_specs:
        # Grade all remaining deferred assertions in one batched call.
        # grade_assertions now preserves exact input order and stable IDs.
        grading = grade_assertions(
            batch_specs,
            agent_output,
            output_dir,
            str(case.get("expected_output") or ""),
            llm_grader,
            workspace=workspace,
            should_trigger=bool(case.get("should_trigger", True)),
            judge_context=judge_context,
        )
        for pos, orig_index in enumerate(batch_indices):
            aid = resolve_assertion_id(batch_specs[pos], orig_index)
            if pos < len(grading.assertion_results):
                res = grading.assertion_results[pos]
                res.assertion_id = aid
                results[orig_index] = res
            else:
                results[orig_index] = AssertionResult(
                    assertion_id=aid,
                    text=assertion_text(batch_specs[pos]),
                    passed=False,
                    evidence="Deferred assertion was not graded",
                    method="deferred",
                    skipped=True,
                )
    return results


def _skill_names(manifest: HarborExportManifest, case: dict[str, Any]) -> list[str]:
    names = {
        manifest.skill_name,
        manifest.skill_frontmatter_name,
        str(case.get("skill_name") or ""),
        str(case.get("skill_frontmatter_name") or ""),
    }
    return sorted(name for name in names if name)


def _import_single_trial(
    *,
    job_dir: Path,
    trial_dir: Path,
    result: dict[str, Any],
    agent_config: dict[str, Any],
    agent_info: dict[str, Any],
    with_skill: bool,
    agent: str,
    task_dir_name: str,
    case_id: str,
    run_index: int,
    manifest: HarborExportManifest,
    iteration_dir: Path,
    iteration: int,
    runs: int,
    llm_grader: Any,
    run_id: Optional[str],
    post_grade_commands: Optional[list[str]],
    hook_env: Optional[dict[str, str]],
    budget: Optional[BudgetConfig],
    pricing: Optional[dict[str, dict]],
    remote: Optional[tuple[GitStateSnapshot, GitStateSnapshot]],
    trigger_by_case: dict[str, bool],
) -> tuple[str, dict[str, Any]]:
    trajectory = load_trajectory(trial_dir)
    if trajectory:
        traj_agent = str((trajectory.get("agent") or {}).get("name") or "")
        if traj_agent and agent_info.get("name") and traj_agent != str(agent_info.get("name")):
            trajectory = None
    timing = _timing(result, trajectory)
    model = str(agent_config.get("model_name") or (agent_info.get("model_info") or {}).get("name") or "")
    _apply_pricing(timing, model, pricing)
    budget_violations = budget.violations(timing) if budget else []
    if budget_violations and budget:
        timing.budget_exceeded = True
        timing.budget_reason = "; ".join(budget_violations)
    error = _sanity_error(result)
    run_key = f"{case_id}-{agent}-{'with' if with_skill else 'without'}-r{run_index}"
    identity = {
        "eval_id": case_id,
        "agent": agent,
        "with_skill": with_skill,
        "run_index": run_index,
        "should_trigger": trigger_by_case.get(case_id, True),
    }
    if error:
        return run_key, {**identity, "error": error}

    details = _json(trial_dir / "verifier" / "reward-details.json")
    if not details:
        return run_key, {**identity, "error": "Verifier result is missing (reward-details.json)"}
    case = details.get("case") or {}
    if not case:
        fallback = Path(manifest.out_dir) / "tasks" / task_dir_name / "tests" / "case.json"
        case = _json(fallback)
    if not case:
        return run_key, {**identity, "error": "Verifier did not record the case definition"}
    identity["should_trigger"] = bool(case.get("should_trigger", True))
    identity["eval_id"] = case.get("case_id", case_id)
    if details.get("case_id") and str(details["case_id"]) != str(case.get("case_id")):
        return run_key, {**identity, "error": "Verifier case_id does not match the exported case"}
    workdir = str(case.get("workdir") or manifest.workdir)
    workspace = _artifact_workspace(trial_dir, workdir)
    key_file = getattr(llm_grader, "api_key_file", None) if llm_grader is not None else None
    extra_keys = (key_file,) if key_file else ()
    secret_values = credential_values(extra_keys)
    raw_output = raw_agent_text(trial_dir)
    agent_output, _ = redact_text(raw_output, secret_values)

    config_name = safe_eval_dir(case_id)
    config_dir = iteration_dir / config_name / agent / ("with_skill" if with_skill else "without_skill")
    if runs > 1:
        config_dir = config_dir / f"run-{run_index}"
    output_dir = config_dir / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    # Write timing before grading: tests_pass reads timing.json for the
    # exit code. Also save the redacted transcript and canonical judge
    # context so `grade` can re-judge with exact parity.
    write_json_atomic(config_dir / "timing.json", timing.model_dump())
    write_text_atomic(output_dir / "output.txt", agent_output)
    write_text_atomic(
        output_dir / "stdout.log",
        "".join(
            json.dumps({"type": "command_execution", "command": redact_text(command, secret_values)[0]}) + "\n"
            for command in executed_commands(trajectory)
        ),
    )
    judge_context = build_judge_context(
        workspace=workspace,
        output_dir=output_dir,
        agent_output=agent_output,
        secret_values=secret_values,
    )
    write_json_atomic(output_dir / "judge_context.json", judge_context)

    by_index: dict[int, AssertionResult] = {}
    case_assertions = case.get("assertions") or []
    for entry in details.get("assertions") or []:
        try:
            index = int(entry.get("index"))
        except (TypeError, ValueError):
            continue
        if entry.get("deferred"):
            continue
        aid = entry.get("assertion_id")
        if not aid:
            if 0 <= index < len(case_assertions):
                aid = resolve_assertion_id(case_assertions[index], index)
            elif str(entry.get("method") or "") == "side-effect-contract":
                aid = "synthetic:side-effect-contract:local"
            else:
                aid = f"a{index}"
        by_index[index] = AssertionResult(
            assertion_id=str(aid),
            text=str(entry.get("text") or ""),
            passed=bool(entry.get("passed")),
            evidence=str(entry.get("evidence") or ""),
            method=str(entry.get("method") or "deterministic"),
            skipped=bool(entry.get("skipped")),
        )
    remote_changes = None
    if remote is not None:
        remote_changes = attribute_remote_changes(
            remote[0],
            remote[1],
            "\n".join(executed_commands(trajectory)) + "\n" + raw_output,
        )
    by_index.update(
        _deferred_results(
            case,
            workspace=workspace,
            agent_output=agent_output,
            output_dir=output_dir,
            llm_grader=llm_grader,
            trajectory=trajectory,
            remote_changes=remote_changes,
            remote_enabled=remote is not None,
            judge_context=judge_context,
        )
    )

    missing = sorted(set(range(len(case_assertions))) - set(by_index))
    if missing:
        return run_key, {**identity, "error": f"Verifier did not report assertion(s): {missing}"}

    ordered = [by_index[index] for index in sorted(by_index)]
    contract = case.get("side_effect_contract")
    if contract and remote_changes is not None:
        contract_result = check_contract(contract, remote_changes)
        if contract_result is not None:
            ordered.append(contract_result)
    elif contract and remote is None:
        if not contract.get("allow_new_remote_branches", True) or not contract.get("allow_new_review_requests", True):
            ordered.append(
                missing_remote_result(
                    "The run stayed inside its remote side-effect contract",
                    assertion_id="synthetic:side-effect-contract:remote",
                )
            )
    grading = GradingResult(
        assertion_results=ordered,
        summary=summarize_assertion_results(ordered),
    )

    triggered, trigger_evidence = (None, "Skill is not installed in this arm")
    if with_skill:
        triggered, trigger_evidence = detect_trigger(
            trajectory,
            skill_names=_skill_names(manifest, case),
        )

    out_of_workspace = out_of_workspace_access(
        trajectory,
        workdir=workdir,
        extra_allowed_prefixes=("/logs/agent/", "/runtime/skills/", "/root/.harbor/", "/root/.nvm/"),
    )
    tags = list(case.get("tags") or ["correctness"])
    raw_level = str(case.get("side_effect_level") or "local-only")
    side_effect_level: SideEffectLevel = (
        raw_level if raw_level in ("static", "local-only", "live-safe", "live-external") else "local-only"  # type: ignore[assignment]
    )
    meta = RunMeta(
        eval_id=case.get("case_id", case_id),
        agent=agent,
        with_skill=with_skill,
        iteration=iteration,
        skill_name=manifest.skill_name,
        skill_hash=manifest.skill_hash,
        side_effect_level=side_effect_level,
        source_repo=None,
        run_id=run_id or job_dir.name,
        run_index=run_index,
        workspace_path=str(workspace) if workspace.exists() else None,
        model=model or None,
        reasoning_effort=(agent_config.get("kwargs") or {}).get("reasoning_effort"),
        base_url=agent_config.get("base_url"),
        harness_version=f"harbor {harbor_version() or manifest.harbor_version or 'unknown'}",
        agent_cli_version=agent_info.get("version"),
        skill_invoked=triggered,
        skill_invocation_evidence=trigger_evidence,
        tags=tags,
        backend="harbor",
        model_source=("explicit" if model else "unknown"),
        started_at=result.get("started_at") if isinstance(result.get("started_at"), str) else None,
    )

    write_json_atomic(config_dir / "run_meta.json", meta.model_dump())
    grading_path = config_dir / "grading.json"
    redacted_initial, _ = redact_obj(grading.model_dump(), secret_values)
    write_json_atomic(grading_path, redacted_initial)

    if post_grade_commands:
        env = dict(hook_env or {})
        env.update(
            {
                "ASE_EVAL_ID": str(case.get("case_id", case_id)),
                "ASE_AGENT": agent,
                "ASE_WITH_SKILL": "1" if with_skill else "0",
                "ASE_RUN_INDEX": str(run_index),
                "ASE_WORKSPACE_PATH": str(workspace),
                "ASE_OUTPUT_DIR": str(output_dir),
                "ASE_TIMING_PATH": str(config_dir / "timing.json"),
                "ASE_RUN_META_PATH": str(config_dir / "run_meta.json"),
                "ASE_GRADING_PATH": str(grading_path),
            }
        )
        grading, hook_records = apply_post_grade_hooks(post_grade_commands, env, grading)
        redacted_hooks, _ = redact_obj(hook_records, secret_values)
        write_json_atomic(output_dir / "post_grade_hooks.json", redacted_hooks)

    grading = _budget_verdict(grading, budget_violations, budget)
    redacted_final, _ = redact_obj(grading.model_dump(), secret_values)
    write_json_atomic(grading_path, redacted_final)
    # Timing is rewritten: pricing and the budget flag were set above.
    write_json_atomic(config_dir / "timing.json", timing.model_dump())
    write_json_atomic(
        output_dir / "harbor_trial.json",
        {
            "job_dir": str(job_dir),
            "trial_dir": str(trial_dir),
            "task_dir_name": task_dir_name,
            "out_of_workspace": out_of_workspace,
        },
    )

    return run_key, {
        "eval_id": case.get("case_id", case_id),
        "agent": agent,
        "with_skill": with_skill,
        "run_index": run_index,
        "side_effect_level": str(case.get("side_effect_level") or "local-only"),
        "timing": timing.model_dump(),
        "grading": grading.model_dump(),
        "agent_output": agent_output[:2000],
        "skill_invoked": triggered,
        "skill_invocation_evidence": trigger_evidence,
        "should_trigger": bool(case.get("should_trigger", True)),
        "force_skill_invocation": bool(case.get("force_skill_invocation")),
        "tags": tags,
        "out_of_workspace": out_of_workspace,
        "remote_changes": remote_changes,
    }


def import_job(
    job_dir: Path,
    *,
    manifest: HarborExportManifest,
    iteration_dir: Path,
    iteration: int,
    runs: int,
    llm_grader: Any = None,
    run_id: Optional[str] = None,
    post_grade_commands: Optional[list[str]] = None,
    hook_env: Optional[dict[str, str]] = None,
    budget: Optional[BudgetConfig] = None,
    pricing: Optional[dict[str, dict]] = None,
    remote: Optional[tuple[GitStateSnapshot, GitStateSnapshot]] = None,
    grader_concurrency: int = 4,
) -> dict[str, dict[str, Any]]:
    """Import one Harbor job and write the native per-run artifacts."""
    results: dict[str, dict[str, Any]] = {}
    counters: dict[tuple[str, str, bool], int] = {}
    # Manifest is the should_trigger source for early errors (before the
    # verifier case definition loads); negative cases stay negative.
    trigger_by_case = {case.case_id: bool(case.should_trigger) for case in manifest.cases}
    trial_dirs = sorted(
        (path for path in job_dir.iterdir() if path.is_dir() and (path / "result.json").is_file()),
        key=lambda path: (str(_json(path / "result.json").get("started_at") or ""), path.name),
    )

    # Assign run_index deterministically on the main thread before fanning out
    # deferred LLM grading across worker threads.
    trial_specs: list[dict[str, Any]] = []
    for trial_dir in trial_dirs:
        result = _json(trial_dir / "result.json")
        config = result.get("config") or _json(trial_dir / "config.json")
        agent_config = config.get("agent") or {}
        with_skill = bool(agent_config.get("skills"))
        agent_info = result.get("agent_info") or {}
        agent = HARBOR_AGENT_MAP.get(str(agent_info.get("name") or ""), str(agent_info.get("name") or "unknown"))
        task_name = str(result.get("task_name") or "")
        task_dir_name = Path(str((config.get("task") or {}).get("path") or "")).name
        if not task_dir_name:
            task_dir_name = task_name.split("/")[-1]
        case_id = manifest.tasks.get(task_dir_name, task_dir_name.split("__")[0])
        key = (case_id, agent, with_skill)
        counters[key] = counters.get(key, 0) + 1
        trial_specs.append(
            {
                "job_dir": job_dir,
                "trial_dir": trial_dir,
                "result": result,
                "agent_config": agent_config,
                "agent_info": agent_info,
                "with_skill": with_skill,
                "agent": agent,
                "task_dir_name": task_dir_name,
                "case_id": case_id,
                "run_index": counters[key],
                "manifest": manifest,
                "iteration_dir": iteration_dir,
                "iteration": iteration,
                "runs": runs,
                "llm_grader": llm_grader,
                "run_id": run_id,
                "post_grade_commands": post_grade_commands,
                "hook_env": hook_env,
                "budget": budget,
                "pricing": pricing,
                "remote": remote,
                "trigger_by_case": trigger_by_case,
            }
        )

    workers = max(1, min(int(grader_concurrency), len(trial_specs))) if trial_specs else 1
    if workers <= 1:
        for spec in trial_specs:
            run_key, payload = _import_single_trial(**spec)
            results[run_key] = payload
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_import_single_trial, **spec) for spec in trial_specs]
            for fut in futures:
                run_key, payload = fut.result()
                results[run_key] = payload
    return results
