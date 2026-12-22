"""Run a paired skill evaluation as Harbor jobs and import the results."""

from __future__ import annotations

import os
import re
import shutil
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import yaml

from agent_skill_eval.atomic import write_json_atomic, write_text_atomic
from agent_skill_eval.backends.harbor.images import ensure_cached_images, validate_docker_image
from agent_skill_eval.git_state import github_repo_slug, repo_project_path, repo_provider
from agent_skill_eval.graders import LLMGrader, resolve_grader_api, validate_base_url
from agent_skill_eval.harbor import require_harbor
from agent_skill_eval.harbor.export import export_suite
from agent_skill_eval.harbor.importer import import_job
from agent_skill_eval.harbor.models import HarborExportManifest
from agent_skill_eval.harbor.remote import snapshot_remote
from agent_skill_eval.hooks import run_suite_hooks
from agent_skill_eval.infra.subprocess import DEFAULT_HARBOR_JOB_TIMEOUT, run_cmd
from agent_skill_eval.models import AgentType, BudgetConfig
from agent_skill_eval.progress import ProgressLog
from agent_skill_eval.redaction import credential_values, redact_tree
from agent_skill_eval.runner import compute_benchmark
from agent_skill_eval.skills import SkillInstaller
from agent_skill_eval.summary import build_run_summary, write_run_summary
from agent_skill_eval.validation import load_and_validate_suite

HARBOR_AGENTS = {
    AgentType.OPENCODE: "opencode-v2",
    AgentType.CLAUDE_CODE: "claude-code",
    AgentType.CODEX: "codex",
}
_AGENT_ERROR_OVERRIDES = {
    "NonZeroAgentExitCodeError",
    "AgentTimeoutError",
    "ContextWindowExceededError",
    "OutputTokenExceededError",
    "ContextLengthExceededError",
    "OutputLengthExceededError",
}


@dataclass
class HarborRunOptions:
    evals_path: Path
    skill_path: Path
    workspace: Path
    iteration: int = 1
    agents: list[AgentType] = field(default_factory=lambda: [AgentType.OPENCODE])
    agent_models: dict[AgentType, Optional[str]] = field(default_factory=dict)
    runs: int = 1
    concurrency: int = 1
    with_baseline: bool = True
    grader_model: str = ""
    grader_base_url: Optional[str] = None
    grader_key_file: Optional[Path] = None
    grader_api_key: Optional[str] = field(default=None, repr=False)
    grader_api_key_env: Optional[str] = None
    grader_allowed_models: Optional[tuple[str, ...]] = None
    eval_ids: list[str] = field(default_factory=list)
    side_effect_levels: list[str] = field(default_factory=list)
    base_image: str = "python:3.12-slim"
    workdir: str = "/app"
    task_version: str = "1.0"
    harbor_bin: Optional[str] = None
    jobs_dir: Optional[Path] = None
    reasoning_effort: Optional[str] = None
    agent_base_url: Optional[str] = None
    agent_api_key_name: Optional[str] = None
    agent_timeout: Optional[int] = None
    agent_retries: Optional[int] = None
    pre_run_commands: list[str] = field(default_factory=list)
    post_grade_commands: list[str] = field(default_factory=list)
    post_run_commands: list[str] = field(default_factory=list)
    budget: Optional[BudgetConfig] = None
    pricing: dict[str, dict] = field(default_factory=dict)
    # Remote checks (pushed, pr-created, remote side-effect rules) run on the
    # host against this repo, before and after the Harbor jobs.
    source_repo: Optional[str] = None
    grader_api: Optional[str] = None
    grader_concurrency: int = 4
    use_image_cache: Optional[bool] = None
    allow_external_skill_links: bool = False
    allow_insecure_base_url: bool = False
    force: bool = False

    def __post_init__(self) -> None:
        # Resolve once so recorded metadata, the credential gate, and the
        # grader that runs all agree on the effective API shape. An invalid
        # shape also fails here, before any Harbor job starts.
        self.grader_base_url, self.grader_api = resolve_grader_api(self.grader_api, self.grader_base_url)
        validate_docker_image(self.base_image)
        validate_base_url(self.grader_base_url, allow_insecure=self.allow_insecure_base_url, what="grader base URL")
        validate_base_url(self.agent_base_url, allow_insecure=self.allow_insecure_base_url, what="harness base URL")


def _slug(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-._")
    return slug[:80] or "job"


def _job_name(skill_name: str, agent: AgentType, with_skill: bool) -> str:
    """Build a bounded job name that never truncates the agent or arm suffix."""
    arm = "with_skill" if with_skill else "without_skill"
    suffix = f"__{agent.value}__{arm}"
    max_prefix = max(1, 80 - len(suffix))
    prefix = re.sub(r"[^A-Za-z0-9._-]+", "-", skill_name).strip("-._")[:max_prefix].rstrip("-._") or "job"
    return f"{prefix}{suffix}"


def _acquire_iteration_lock(iteration_dir: Path) -> Path:
    iteration_dir.mkdir(parents=True, exist_ok=True)
    lock = iteration_dir / ".iteration.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise RuntimeError(
            f"Iteration lock already exists at {lock}; another Harbor run may be writing to this iteration. "
            "If it is stale, delete the lockfile and retry."
        ) from None
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(f"pid={os.getpid()} started={datetime.now(timezone.utc).isoformat()}\n")
    return lock


def _release_iteration_lock(lock: Path) -> None:
    try:
        lock.unlink(missing_ok=True)
    except OSError:
        pass


def _agent_name(agent: AgentType) -> str:
    try:
        return HARBOR_AGENTS[agent]
    except KeyError as exc:
        raise ValueError(f"Agent '{agent.value}' has no Harbor adapter. Use opencode, claude-code, or codex.") from exc


def _arm_task_names(manifest: HarborExportManifest, with_skill: bool) -> list[str]:
    """Exact task names for one arm.

    Do not use suffix globs: a case id can itself end in ``__with`` or
    ``__without``, and a glob would silently drop it from one arm.
    """
    want = "with" if with_skill else "without"
    return sorted(task for task, arm in manifest.task_arms.items() if arm == "both" or arm == want)


def _expected_run_keys(manifest: HarborExportManifest, agent: AgentType, with_skill: bool, runs: int) -> list[str]:
    """Run keys the importer uses, for every trial Harbor should have produced."""
    arm = "with" if with_skill else "without"
    return [
        f"{manifest.tasks[task]}-{agent.value}-{arm}-r{index}"
        for task in _arm_task_names(manifest, with_skill)
        for index in range(1, max(runs, 1) + 1)
    ]


def _job_config(
    *,
    job_name: str,
    jobs_dir: Path,
    tasks_dir: Path,
    task_names: list[str],
    agent: AgentType,
    model: Optional[str],
    with_skill: bool,
    skill_path: Path,
    runs: int,
    concurrency: int,
    base_url: Optional[str],
    api_key_name: Optional[str] = None,
    reasoning_effort: Optional[str],
    timeout: Optional[int],
    retries: Optional[int],
) -> dict:
    agent_entry: dict = {"name": _agent_name(agent)}
    if model:
        agent_entry["model_name"] = model
    if base_url:
        agent_entry["base_url"] = base_url
    if api_key_name:
        agent_entry["model_api_key_name"] = api_key_name
    if timeout:
        agent_entry["override_timeout_sec"] = float(timeout)
    if reasoning_effort:
        agent_entry["kwargs"] = {"reasoning_effort": reasoning_effort}
    if with_skill:
        agent_entry["skills"] = [str(skill_path)]
    return {
        "job_name": job_name,
        "jobs_dir": str(jobs_dir),
        "n_attempts": max(runs, 1),
        "n_concurrent_trials": max(concurrency, 1),
        "agent_setup_timeout_multiplier": 3.0,
        "retry": {"max_retries": max(retries if retries is not None else 1, 0)},
        "override_error_policy": {name: {"has_valid_reward": False} for name in sorted(_AGENT_ERROR_OVERRIDES)},
        "datasets": [
            {
                "path": str(tasks_dir),
                "task_names": task_names,
            }
        ],
        "agents": [agent_entry],
        "environment": {"type": "docker"},
    }


def _write_job_config(path: Path, config: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomic(path, yaml.safe_dump(config, sort_keys=False, allow_unicode=True))


def run_harbor(options: HarborRunOptions) -> Path:
    """Export, run both arms as Harbor jobs, import, and write the summary."""
    harbor_bin = options.harbor_bin or shutil.which("harbor") or "harbor"
    require_harbor()

    missing_models = [agent.value for agent in options.agents if not options.agent_models.get(agent)]
    if missing_models:
        flags = ", ".join(f"--agent-model {name}=<provider/model>" for name in missing_models)
        raise ValueError(f"The Harbor backend needs an explicit model for each agent: {flags}")

    skill_path = options.skill_path.resolve()
    installer = SkillInstaller(skill_path, allow_external_skill_links=options.allow_external_skill_links)
    skill_hash = installer.content_hash()
    skill_size = installer.size_metrics()
    skill_name = installer.skill_name
    iteration_dir = options.workspace / f"{skill_name}-workspace" / f"iteration-{options.iteration}"
    # Iteration safety on Harbor too: refuse to overwrite a completed
    # iteration unless forced (export below rmtrees its output dir).
    if not options.force and ((iteration_dir / "summary.json").exists() or (iteration_dir / "benchmark.json").exists()):
        raise ValueError(
            f"Iteration {options.iteration} already has results in {iteration_dir}. "
            "Use --force to overwrite or a new --iteration."
        )

    lock = _acquire_iteration_lock(iteration_dir)
    try:
        return _run_harbor_locked(
            options=options,
            harbor_bin=harbor_bin,
            skill_path=skill_path,
            skill_hash=skill_hash,
            skill_size=skill_size,
            skill_name=skill_name,
            iteration_dir=iteration_dir,
        )
    finally:
        _release_iteration_lock(lock)


def _run_harbor_locked(
    *,
    options: HarborRunOptions,
    harbor_bin: str,
    skill_path: Path,
    skill_hash: str,
    skill_size: dict[str, Any],
    skill_name: str,
    iteration_dir: Path,
) -> Path:
    harbor_dir = iteration_dir / "harbor"
    run_id = uuid.uuid4().hex[:8]
    # Scope jobs, exports, and configs to this run_id so repeated or parallel
    # runs never clobber one another or reuse stale Harbor trial caches.
    jobs_dir = (options.jobs_dir or harbor_dir / "jobs") / run_id
    export_dir = harbor_dir / "exports" / run_id
    configs_dir = harbor_dir / "configs" / run_id

    progress = ProgressLog(iteration_dir / "progress.jsonl", append=False)
    progress.emit(
        "suite_started",
        backend="harbor",
        skill_name=skill_name,
        iteration=options.iteration,
        run_id=run_id,
        agents=[agent.value for agent in options.agents],
    )

    # Auto-enable cached shared Docker base images for real `harbor` binaries
    # unless explicitly disabled; custom fake binaries in unit tests stay fast
    # unless `use_image_cache=True` is requested explicitly.
    enable_cache = options.use_image_cache if options.use_image_cache is not None else Path(harbor_bin).name == "harbor"
    prebuilt_env_image: str | None = None
    prebuilt_verifier_image: str | None = None
    if enable_cache:
        prebuilt_env_image, prebuilt_verifier_image = ensure_cached_images(options.base_image)
        progress.emit(
            "harbor_images_ready",
            env_image=prebuilt_env_image,
            verifier_image=prebuilt_verifier_image,
        )

    manifest: HarborExportManifest = export_suite(
        evals_path=options.evals_path,
        skill_path=skill_path,
        out_dir=export_dir,
        base_image=options.base_image,
        workdir=options.workdir,
        task_version=options.task_version,
        eval_ids=options.eval_ids,
        side_effect_levels=options.side_effect_levels,
        force=True,
        allow_external_skill_links=options.allow_external_skill_links,
        prebuilt_env_image=prebuilt_env_image,
        prebuilt_verifier_image=prebuilt_verifier_image,
    )
    tasks_dir = export_dir / "tasks"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    try:
        jobs_dir.chmod(0o700)
    except OSError:
        pass

    suite, _report = load_and_validate_suite(
        options.evals_path,
        options.eval_ids,
        options.side_effect_levels,
    )
    evals_meta = {
        "schema_version": 1,
        "backend": "harbor",
        "skill_name": skill_name,
        "skill_hash": skill_hash,
        "skill_size": skill_size,
        "evals": [case.model_dump() for case in suite.evals],
        "source_repo": options.source_repo,
        "selected_eval_ids": options.eval_ids,
        "selected_side_effect_levels": options.side_effect_levels,
        "grader": {
            "model": options.grader_model,
            "base_url": options.grader_base_url,
            "api": options.grader_api,
            "key_file": str(options.grader_key_file) if options.grader_key_file else None,
            "allowed_models": list(options.grader_allowed_models) if options.grader_allowed_models else None,
        },
    }
    write_json_atomic(iteration_dir / "evals_meta.json", evals_meta)

    # Build the grader before any Harbor job runs: an invalid grader config
    # must fail fast here, not after every job has finished.
    grader = _make_grader(options)

    budget = options.budget if options.budget and options.budget.enabled else None
    hook_env = {
        "ASE_SKILL_NAME": skill_name,
        "ASE_SKILL_HASH": skill_hash,
        "ASE_SKILL_DIR": str(skill_path),
        "ASE_EVALS_PATH": str(options.evals_path),
        "ASE_ITERATION": str(options.iteration),
        "ASE_ITERATION_DIR": str(iteration_dir),
        "ASE_WORKSPACE_BASE": str(options.workspace),
        "ASE_SOURCE_REPO": options.source_repo or "",
        "ASE_RUN_ID": run_id,
        "ASE_EVAL_IDS": ",".join(case.case_id for case in manifest.cases),
        "ASE_SIDE_EFFECT_LEVELS": ",".join(sorted({case.side_effect_level for case in manifest.cases})),
    }
    hook_records: dict[str, list[dict]] = {"pre_run": [], "post_run": []}
    if options.pre_run_commands:
        # A failing pre-run hook raises HookError before Harbor starts.
        hook_records["pre_run"] = run_suite_hooks(options.pre_run_commands, hook_env, label="pre-run", fail_fast=True)

    remote_pre = snapshot_remote(options.source_repo) if options.source_repo else None
    started = time.time()
    job_dirs: list[Path] = []
    expected_keys: list[str] = []
    expected_identity: dict[str, dict] = {}
    failed_jobs: list[str] = []

    has_live_remote = bool(options.source_repo) or any(
        case.side_effect_level in {"live-safe", "live-external"} for case in manifest.cases
    )

    job_specs: list[dict[str, Any]] = []
    cases_by_id = {case.case_id: case for case in manifest.cases}
    for agent in options.agents:
        model = options.agent_models.get(agent)
        arms = [True, False] if options.with_baseline else [True]
        for with_skill in arms:
            task_names = _arm_task_names(manifest, with_skill)
            if not task_names:
                continue
            name = _job_name(skill_name, agent, with_skill)
            expected_keys.extend(_expected_run_keys(manifest, agent, with_skill, options.runs))
            for task in task_names:
                case_id = manifest.tasks[task]
                case = cases_by_id.get(case_id)
                for index in range(1, max(options.runs, 1) + 1):
                    key = f"{case_id}-{agent.value}-{'with' if with_skill else 'without'}-r{index}"
                    expected_identity[key] = {
                        "eval_id": case_id,
                        "agent": agent.value,
                        "with_skill": with_skill,
                        "run_index": index,
                        "should_trigger": bool(getattr(case, "should_trigger", True)),
                    }
            job_specs.append(
                {
                    "job_name": name,
                    "agent": agent,
                    "model": model,
                    "with_skill": with_skill,
                    "task_names": task_names,
                }
            )

    # Run (agent, arm) jobs in parallel for static/local-only suites while
    # respecting the global trial concurrency budget. Serialize whenever live
    # remote effects or --source-repo are active so remote attribution cannot collide.
    if has_live_remote or options.concurrency <= 1 or len(job_specs) <= 1:
        job_workers = 1
    else:
        job_workers = min(len(job_specs), options.concurrency)
    per_job_concurrency = max(1, options.concurrency // job_workers)

    def _execute_job(spec: dict[str, Any]) -> tuple[str, int, Path, str | None]:
        jname = spec["job_name"]
        task_names = spec["task_names"]
        config = _job_config(
            job_name=jname,
            jobs_dir=jobs_dir,
            tasks_dir=tasks_dir,
            task_names=task_names,
            agent=spec["agent"],
            model=spec["model"],
            with_skill=spec["with_skill"],
            skill_path=skill_path,
            runs=options.runs,
            concurrency=per_job_concurrency,
            base_url=options.agent_base_url,
            api_key_name=options.agent_api_key_name,
            reasoning_effort=options.reasoning_effort,
            timeout=options.agent_timeout,
            retries=options.agent_retries,
        )
        config_path = configs_dir / f"{jname}.yaml"
        _write_job_config(config_path, config)
        per_trial_timeout = float(options.agent_timeout) if options.agent_timeout else 300.0
        job_timeout = max(
            DEFAULT_HARBOR_JOB_TIMEOUT,
            per_trial_timeout * max(len(task_names), 1) * max(options.runs, 1) + 600.0,
        )
        progress.emit(
            "harbor_job_started",
            job_name=jname,
            agent=spec["agent"].value,
            with_skill=spec["with_skill"],
            tasks=len(task_names),
            concurrency=per_job_concurrency,
        )
        completed = run_cmd(
            [harbor_bin, "run", "-c", str(config_path), "--yes"],
            timeout=job_timeout,
            capture_output=False,
            text=False,
            check=False,
        )
        job_dir = jobs_dir / jname
        progress.emit(
            "harbor_job_finished",
            job_name=jname,
            returncode=completed.returncode,
            has_result=(job_dir / "result.json").is_file(),
        )
        missing_result_err = None
        if completed.returncode == 0 and not (job_dir / "result.json").is_file():
            missing_result_err = f"Harbor did not write a result for {jname}: {job_dir}"
        return jname, completed.returncode, job_dir, missing_result_err

    try:
        job_outcomes: list[tuple[str, int, Path, str | None]] = []
        if job_workers <= 1:
            for spec in job_specs:
                job_outcomes.append(_execute_job(spec))
        else:
            with ThreadPoolExecutor(max_workers=job_workers) as pool:
                futures = [pool.submit(_execute_job, spec) for spec in job_specs]
                for fut in futures:
                    job_outcomes.append(fut.result())

        for jname, returncode, job_dir, missing_result_err in job_outcomes:
            if returncode != 0:
                failed_jobs.append(f"{jname} (exit {returncode})")
            # Keep results from arms that did finish, even if another arm failed.
            if (job_dir / "result.json").is_file():
                job_dirs.append(job_dir)
            elif missing_result_err:
                raise RuntimeError(missing_result_err)

        remote_pair = None
        if remote_pre is not None and options.source_repo:
            remote_pair = (remote_pre, snapshot_remote(options.source_repo))
        results: dict[str, dict] = {}
        progress.emit("harbor_import_started", jobs=len(job_dirs), grader_concurrency=options.grader_concurrency)
        for job_dir in job_dirs:
            results.update(
                import_job(
                    job_dir,
                    manifest=manifest,
                    iteration_dir=iteration_dir,
                    iteration=options.iteration,
                    runs=options.runs,
                    llm_grader=grader,
                    run_id=run_id,
                    post_grade_commands=options.post_grade_commands,
                    hook_env=hook_env,
                    budget=budget,
                    pricing=options.pricing,
                    remote=remote_pair,
                    grader_concurrency=options.grader_concurrency,
                )
            )
    finally:
        # Harbor stores the raw agent home, session database included. An agent that
        # prints its environment leaves the key there. Mask it after grading, and also
        # when a job or the import fails.
        key_files = (options.grader_key_file,) if options.grader_key_file else ()
        secret_values = credential_values(key_files)
        if options.grader_api_key and options.grader_api_key not in secret_values:
            secret_values.append(options.grader_api_key)
        redacted_files = redact_tree(jobs_dir, secret_values)
        if redacted_files:
            progress.emit("harbor_artifacts_redacted", files=redacted_files)
    progress.emit("harbor_import_finished", trials_imported=len(results))

    # A trial that Harbor dropped must show as an error. Otherwise pass^k and
    # the intervals would use fewer runs than requested, with no warning.
    for key in expected_keys:
        if key not in results:
            results[key] = {
                **expected_identity.get(key, {}),
                "error": "Harbor produced no trial for this run (missing from the job directory)",
            }

    benchmark = compute_benchmark(
        results,
        options.agents,
        options.with_baseline,
        grader_model=options.grader_model or None,
        backend="harbor",
        agent_models=options.agent_models or None,
    )
    write_json_atomic(iteration_dir / "benchmark.json", benchmark.model_dump())

    provider = repo_provider(options.source_repo) if options.source_repo else None
    cleanup_branches = sorted(
        {
            branch
            for result in results.values()
            for branch in ((result.get("remote_changes") or {}).get("branches") or [])
        }
    )
    cleanup_prs = sorted(
        {
            int(pr["number"])
            for result in results.values()
            for pr in ((result.get("remote_changes") or {}).get("prs") or [])
            if pr.get("number") is not None and str(pr.get("state") or "OPEN").upper() in {"OPEN", "OPENED"}
        }
    )
    cleanup = {
        "source_repo": options.source_repo,
        "source_repo_provider": provider,
        "source_repo_project": repo_project_path(options.source_repo) if options.source_repo else None,
        "source_repo_slug": github_repo_slug(options.source_repo),
        "remote_branches": cleanup_branches,
        "pr_numbers": [] if provider == "gitlab" else cleanup_prs,
        "merge_request_numbers": cleanup_prs if provider == "gitlab" else [],
        "workspaces": [],
    }
    write_json_atomic(iteration_dir / "cleanup.json", cleanup)

    summary = build_run_summary(
        skill_name=skill_name,
        iteration=options.iteration,
        run_id=run_id,
        agents=[agent.value for agent in options.agents],
        eval_ids=[case.case_id for case in manifest.cases],
        side_effect_levels=sorted({case.side_effect_level for case in manifest.cases}),
        runs=options.runs,
        with_baseline=options.with_baseline,
        duration_seconds=time.time() - started,
        results=results,
        benchmark=benchmark.model_dump(),
        cleanup=cleanup,
        skill_hash=skill_hash,
        skill_size=skill_size,
        budget=budget.model_dump() if budget else None,
        hooks=hook_records,
        backend="harbor",
    )
    write_run_summary(iteration_dir, summary)
    if options.post_run_commands:
        hook_records["post_run"] = run_suite_hooks(
            options.post_run_commands, hook_env, label="post-run", fail_fast=False
        )
        summary["hooks"] = hook_records
        write_run_summary(iteration_dir, summary)
    if failed_jobs:
        progress.emit("suite_failed", failed_jobs=failed_jobs)
        raise RuntimeError(
            "Harbor exited with an error for: "
            + ", ".join(failed_jobs)
            + f". Partial results were written to {iteration_dir}."
        )
    progress.emit(
        "suite_completed",
        backend="harbor",
        runs_completed=summary.get("runs_completed", 0),
        duration_seconds=round(time.time() - started, 2),
    )
    return iteration_dir


def _make_grader(options: HarborRunOptions):
    if not options.grader_model:
        return None
    if not LLMGrader.has_credentials(
        options.grader_key_file,
        options.grader_api,
        options.grader_base_url,
        api_key=options.grader_api_key,
        api_key_env=options.grader_api_key_env,
    ):
        return None
    return LLMGrader(
        model=options.grader_model,
        base_url=options.grader_base_url,
        api_key_file=options.grader_key_file,
        api_key=options.grader_api_key,
        api_key_env=options.grader_api_key_env,
        allowed_models=options.grader_allowed_models,
        api=options.grader_api,
        allow_insecure_base_url=options.allow_insecure_base_url,
    )
