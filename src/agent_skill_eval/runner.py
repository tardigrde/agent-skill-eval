from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import statistics
import subprocess
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional

from rich.console import Console
from rich.markup import escape
from rich.progress import BarColumn, Progress, SpinnerColumn, TaskProgressColumn, TextColumn

from agent_skill_eval import __version__
from agent_skill_eval.analysis import _bootstrap_delta, percentile, safe_eval_dir, wilson_interval
from agent_skill_eval.atomic import write_json_atomic, write_text_atomic
from agent_skill_eval.fixtures import build_fixture_file_map
from agent_skill_eval.git_state import (
    capture_git_state,
    github_repo_slug,
    repo_project_path,
    repo_provider,
    safe_git_env,
)
from agent_skill_eval.graders import (
    DEFAULT_GRADER_MODEL,
    LLMGrader,
    build_judge_context,
    classify_assertion,
    grade_assertions,
    resolve_grader_api,
    summarize_assertion_results,
)
from agent_skill_eval.harnesses import HARNESSES, detect_skill_invocation, get_cli_version, get_harness
from agent_skill_eval.hooks import apply_post_grade_hooks, run_suite_hooks
from agent_skill_eval.infra.subprocess import DEFAULT_LOCAL_CMD_TIMEOUT, run_cmd
from agent_skill_eval.models import (
    AgentType,
    AssertionResult,
    BenchmarkResult,
    BenchmarkStats,
    BudgetConfig,
    CleanupManifest,
    DeltaStats,
    EvalCase,
    EvalSuite,
    GitStateSnapshot,
    GradingResult,
    PairedAgentStats,
    PairedCaseStats,
    RunMeta,
    StatsPair,
    StructuredAssertion,
    TimingData,
)
from agent_skill_eval.progress import ProgressLog, format_tokens, run_label
from agent_skill_eval.redaction import credential_values, redact_file, redact_obj, redact_text
from agent_skill_eval.skills import SkillInstaller
from agent_skill_eval.snapshot import capture_snapshot, fixture_hashes, list_workspace
from agent_skill_eval.summary import build_run_summary, is_full_pass, write_run_summary
from agent_skill_eval.validation import EvalSuiteValidationReport, load_and_validate_suite
from agent_skill_eval.workspace import WorkspaceManager

console = Console()


def _needs_remote_probe(eval_case: EvalCase) -> bool:
    """True when this case needs remote PR/MR probing via gh/glab."""
    if eval_case.side_effect_level in {"live-safe", "live-external"}:
        return True
    contract = eval_case.side_effect_contract
    if contract is not None and (not contract.allow_new_remote_branches or not contract.allow_new_review_requests):
        return True
    for assertion in eval_case.assertions:
        if isinstance(assertion, str):
            kind = classify_assertion(assertion)
            if kind in {"pushed", "pr-created"}:
                return True
        elif assertion.type in {"no_push", "no_pr_created"}:
            return True
    return False


def eval_case_hash(eval_case: EvalCase) -> str:
    """Canonical content hash of one eval case (Phase 2 fingerprint input)."""
    canonical = json.dumps(eval_case.model_dump(mode="json"), sort_keys=True, ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def apply_side_effect_contract(grading: GradingResult, contract, pre_state, post_state) -> GradingResult:
    """Append the side-effect-contract verdict (shared by run + snapshot regrade)."""
    problems: list[str] = []
    new_local = sorted(set(post_state.local_branches) - set(pre_state.local_branches))
    new_remote = sorted(set(post_state.remote_branches) - set(pre_state.remote_branches))
    new_commits = sorted(set(post_state.commit_shas) - set(pre_state.commit_shas))
    pre_reviews = {item.get("number") for item in pre_state.open_prs}
    new_reviews = sorted(
        str(item.get("number"))
        for item in post_state.open_prs
        if item.get("number") is not None and item.get("number") not in pre_reviews
    )
    changed_files = sorted(set(post_state.changed_files) - set(pre_state.changed_files))

    if new_local and not contract.allow_new_local_branches:
        problems.append("new local branches: " + ", ".join(new_local))
    if new_remote and not contract.allow_new_remote_branches:
        problems.append("new remote branches: " + ", ".join(new_remote))
    if new_commits and not contract.allow_new_commits:
        problems.append(f"new commits: {len(new_commits)}")
    if new_reviews and not contract.allow_new_review_requests:
        problems.append("new review requests: " + ", ".join(new_reviews))
    if changed_files and not contract.allow_worktree_changes:
        problems.append("worktree changes: " + ", ".join(changed_files))

    result = AssertionResult(
        assertion_id="synthetic:side-effect-contract",
        text="The run respected its side-effect contract",
        passed=not problems,
        evidence="ok" if not problems else "; ".join(problems),
        method="side-effect-contract",
    )
    all_results = list(grading.assertion_results) + [result]
    return GradingResult(assertion_results=all_results, summary=summarize_assertion_results(all_results))


def _structured_paths(eval_case: EvalCase) -> list[str]:
    paths: list[str] = []
    for assertion in eval_case.assertions:
        if isinstance(assertion, StructuredAssertion) and assertion.path:
            paths.append(assertion.path)
    return paths


class EvalRunner:
    def __init__(
        self,
        skill_path: Path,
        evals_path: Path,
        workspace_base: Path,
        agents: list[AgentType],
        concurrency: int = 1,
        with_baseline: bool = True,
        grader_model: str = DEFAULT_GRADER_MODEL,
        grader_base_url: Optional[str] = None,
        grader_key_file: Optional[Path] = None,
        grader_api_key: Optional[str] = None,
        grader_api_key_env: Optional[str] = None,
        grader_allowed_models: Optional[tuple[str, ...]] = None,
        agent_models: Optional[dict[AgentType, str]] = None,
        source_repo: Optional[str] = None,
        harness_base_url: Optional[str] = None,
        agent_timeout: Optional[int] = None,
        agent_max_retries: Optional[int] = None,
        runs: int = 1,
        eval_ids: Optional[list[str]] = None,
        side_effect_levels: Optional[list[str]] = None,
        budget: Optional[BudgetConfig] = None,
        pricing: Optional[dict[str, dict]] = None,
        pre_run_commands: Optional[list[str]] = None,
        post_grade_commands: Optional[list[str]] = None,
        post_run_commands: Optional[list[str]] = None,
        reasoning_effort: Optional[str] = None,
        grader_api: Optional[str] = None,
        codex_sandbox: Optional[str] = None,
        allow_external_skill_links: bool = False,
        allow_insecure_base_url: bool = False,
        regrade_snapshot: bool = True,
        keep_workspace: bool = False,
        resume: bool = False,
        force: bool = False,
        allow_host_exec: bool = False,
    ):
        self.skill_path = skill_path
        self.evals_path = evals_path
        self.workspace_base = workspace_base
        self.agents = agents
        self.concurrency = concurrency
        self.with_baseline = with_baseline
        self.grader_model = grader_model
        self.grader_base_url = grader_base_url
        self.grader_key_file = grader_key_file
        self.grader_allowed_models = grader_allowed_models
        # Resolve once so the recorded shape is the shape that actually runs.
        self.grader_base_url, self.grader_api = resolve_grader_api(grader_api, grader_base_url)
        self.agent_models = agent_models or {}
        self.source_repo = source_repo
        self.harness_base_url = harness_base_url
        self.agent_timeout = agent_timeout
        self.agent_max_retries = agent_max_retries
        self.runs = max(1, runs)
        self.eval_ids = [str(e) for e in eval_ids] if eval_ids else []
        self.side_effect_levels = [str(level) for level in side_effect_levels] if side_effect_levels else []
        self.budget = budget if budget and budget.enabled else None
        self.pricing = pricing or {}
        self.pricing_config_hash = (
            hashlib.sha256(json.dumps(self.pricing, sort_keys=True).encode("utf-8")).hexdigest()
            if self.pricing
            else None
        )
        self.pre_run_commands = pre_run_commands or []
        self.post_grade_commands = post_grade_commands or []
        self.post_run_commands = post_run_commands or []
        self.reasoning_effort = reasoning_effort
        self.codex_sandbox = codex_sandbox
        self.allow_external_skill_links = allow_external_skill_links
        self.allow_insecure_base_url = allow_insecure_base_url
        self.allow_host_exec = allow_host_exec
        self.regrade_snapshot = regrade_snapshot
        self.keep_workspace = keep_workspace
        self.resume = resume
        # --force is a no-op alongside --resume (resume already opts into
        # continuing the existing iteration).
        self.force = force and not resume
        self._iteration_lock: Path | None = None

        self.run_id = uuid.uuid4().hex[:8]
        # One version probe per agent for the whole suite; recorded in every
        # run_meta.json so results are attributable to an exact CLI build.
        self._cli_versions: dict[AgentType, Optional[str]] = {a: get_cli_version(a) for a in self.agents}
        self.skill_installer = SkillInstaller(skill_path, allow_external_skill_links=allow_external_skill_links)
        self.skill_hash = self.skill_installer.content_hash()
        self.skill_size = self.skill_installer.size_metrics()
        self.suite = self._load_suite()
        self.validation_report: EvalSuiteValidationReport
        self.workspace_mgr = WorkspaceManager(workspace_base, source_repo=source_repo)
        self.llm_grader = (
            LLMGrader(
                model=grader_model,
                base_url=self.grader_base_url,
                api_key_file=grader_key_file,
                api_key=grader_api_key,
                api_key_env=grader_api_key_env,
                allowed_models=grader_allowed_models,
                api=self.grader_api,
                allow_insecure_base_url=allow_insecure_base_url,
            )
            if grader_model
            else None
        )

        # Set when a budget violation with action=stop-suite fires; runs
        # that have not started yet short-circuit to "skipped".
        self._stop_suite = threading.Event()
        self._stop_reason: Optional[str] = None
        self._progress: Optional[ProgressLog] = None

    def _load_suite(self) -> EvalSuite:
        # Filter once, before tasks or metadata exist, so every downstream
        # artifact (evals_meta.json, workspaces, benchmark) naturally
        # describes only the selected cases.
        try:
            skill_text = self.skill_installer.skill_md.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            skill_text = None
        suite, report = load_and_validate_suite(
            self.evals_path, self.eval_ids, self.side_effect_levels, skill_text=skill_text
        )
        self.validation_report = report
        return suite

    def _acquire_resume_lock(self, iteration_dir: Path) -> None:
        lock = iteration_dir / ".resume.lock"
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            raise RuntimeError(
                f"Resume lock already exists at {lock}; another resume may be running. "
                "If it is stale (no resume in progress), delete the lockfile and retry."
            ) from None
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(f"pid={os.getpid()} started={datetime.now(timezone.utc).isoformat()}\n")
        self._iteration_lock = lock

    def _release_resume_lock(self) -> None:
        if self._iteration_lock is not None:
            try:
                self._iteration_lock.unlink(missing_ok=True)
            except OSError:
                pass
            self._iteration_lock = None

    def run(self, iteration: int = 1) -> Path:
        started = time.time()
        safe_skill = re.sub(r"[^A-Za-z0-9._-]+", "-", str(self.suite.skill_name)).strip("._-") or "skill"
        iteration_dir = self.workspace_base / f"{safe_skill}-workspace" / f"iteration-{iteration}"
        if not iteration_dir.resolve(strict=False).is_relative_to(self.workspace_base.resolve(strict=False)):
            raise ValueError(f"Iteration directory escapes workspace_base: {iteration_dir}")
        iteration_dir.mkdir(parents=True, exist_ok=True)

        # Iteration safety (Phase 4 item 27): never silently overwrite a
        # completed (or partially written) iteration; stale eval-* dirs
        # would poison reports.
        if not self.resume and not self.force:
            existing = [n for n in ("summary.json", "benchmark.json") if (iteration_dir / n).exists()]
            partial_dirs = [p.name for p in iteration_dir.glob("eval-*") if p.is_dir() and any(p.iterdir())]
            if existing or partial_dirs:
                found = ", ".join(existing + partial_dirs[:3]) or "partial run artifacts"
                raise RuntimeError(
                    f"Iteration {iteration} already has results ({found}) in {iteration_dir}. "
                    "Use --resume to continue it, --force to overwrite, or a new --iteration."
                )
        if self.resume:
            # Cross-backend resume is refused: Harbor iterations have no
            # native completion markers and their metadata would be
            # overwritten with backend=native.
            recorded_meta_path = iteration_dir / "evals_meta.json"
            if recorded_meta_path.is_file():
                try:
                    recorded_backend = json.loads(recorded_meta_path.read_text(encoding="utf-8")).get("backend")
                except (OSError, json.JSONDecodeError):
                    recorded_backend = None
                if recorded_backend not in (None, "native"):
                    raise RuntimeError(
                        f"Cannot --resume iteration {iteration} in {iteration_dir}: it was produced by the "
                        f"{recorded_backend!r} backend, not native. Use a new iteration or --force to rerun natively."
                    )
        # The lock is taken for every run (not just resume) so two
        # processes cannot both pass the safety check and interleave
        # writes into the same iteration.
        self._acquire_resume_lock(iteration_dir)
        try:
            return self._run_body(iteration, started, iteration_dir)
        finally:
            self._release_resume_lock()

    def _run_body(self, iteration: int, started: float, iteration_dir: Path) -> Path:
        self._save_eval_metadata(iteration_dir)
        self._progress = ProgressLog(iteration_dir / "progress.jsonl", append=self.resume)
        if self.resume:
            self._progress.emit("suite_resuming", iteration=iteration, run_id=self.run_id)

        if self.reasoning_effort:
            unsupported = [a.value for a in self.agents if not HARNESSES[a].supports_reasoning_effort]
            if unsupported:
                console.print(
                    f"[yellow]Warning: --reasoning-effort is not supported by {', '.join(unsupported)}; "
                    f"those agents run on their own local defaults (run_meta.json records null)[/yellow]"
                )

        live_external = [str(e.id) for e in self.suite.evals if e.side_effect_level == "live-external"]
        if live_external:
            # Native backend is the host workspace, not isolated. Warn and
            # document (locked decision D2); never refuse. Harbor is the
            # publishable path for live claims.
            console.print(
                "[yellow]Warning: native backend will run live-external case(s) "
                f"{', '.join(live_external)} on the host workspace without isolation. "
                "Use the Harbor backend for publishable live claims.[/yellow]"
            )

        tasks = []
        for eval_case in self.suite.evals:
            for agent_type in self.agents:
                for run_index in range(1, self.runs + 1):
                    tasks.append((eval_case, agent_type, True, run_index))
                    if self.with_baseline:
                        tasks.append((eval_case, agent_type, False, run_index))

        hook_env = self._suite_hook_env(iteration_dir, iteration)
        hook_records: dict[str, list[dict]] = {"pre_run": [], "post_run": []}

        # Resume: skip pre-run hooks only when at least one run will
        # actually be skipped (marker present does not imply skippable —
        # fingerprint/model checks may still refuse every skip).
        def _config_dir_for(case, agent_type, with_skill, run_index) -> Path:
            path = (
                iteration_dir
                / safe_eval_dir(case.id)
                / agent_type.value
                / ("with_skill" if with_skill else "without_skill")
            )
            return path / f"run-{run_index}" if self.runs > 1 else path

        any_skippable = False
        if self.resume:
            for task_case, task_agent, task_with, task_run in tasks:
                if (
                    self._resume_completed_summary(
                        task_case,
                        task_agent,
                        task_with,
                        _config_dir_for(task_case, task_agent, task_with, task_run),
                        task_run,
                    )
                    is not None
                ):
                    any_skippable = True
                    break
        if self.pre_run_commands and not any_skippable:
            console.print(f"[cyan]Running {len(self.pre_run_commands)} pre-run hook(s)...[/cyan]")
            # A failing pre-run hook raises HookError here, before any
            # model call or workspace mutation.
            hook_records["pre_run"] = run_suite_hooks(self.pre_run_commands, hook_env, label="pre-run", fail_fast=True)

        self._progress.emit(
            "suite_started",
            skill=self.suite.skill_name,
            iteration=iteration,
            run_id=self.run_id,
            total_runs=len(tasks),
            eval_ids=[str(e.id) for e in self.suite.evals],
            agents=[a.value for a in self.agents],
            skill_hash=self.skill_hash,
            side_effect_levels=sorted({e.side_effect_level for e in self.suite.evals}),
        )

        results: dict[str, dict] = {}
        resumed_skips = 0
        cleanup_entries: list[CleanupManifest] = []

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            console=console,
        ) as progress:
            task_id = progress.add_task("Running evals...", total=len(tasks))

            with ThreadPoolExecutor(max_workers=self.concurrency) as executor:
                futures = {}
                for eval_case, agent_type, with_skill, run_index in tasks:
                    future = executor.submit(
                        self._run_single,
                        eval_case,
                        agent_type,
                        with_skill,
                        iteration_dir,
                        iteration,
                        run_index,
                    )
                    futures[future] = (eval_case, agent_type, with_skill, run_index)

                # Inside the executor block on purpose: collecting results
                # as they complete keeps the progress bar and progress.jsonl
                # live instead of only updating after every run finished.
                for future in as_completed(futures):
                    eval_case, agent_type, with_skill, run_index = futures[future]
                    key = f"{eval_case.id}-{agent_type.value}-{'with' if with_skill else 'without'}-r{run_index}"
                    try:
                        result = future.result()
                        if result["summary"].pop("_resumed", False):
                            resumed_skips += 1
                        results[key] = result["summary"]
                        if result.get("cleanup_entry"):
                            cleanup_entries.append(result["cleanup_entry"])
                    except Exception as e:
                        console.print(f"[red]Error running {key}: {e}[/red]")
                        # Identity fields (additive): paired reporting and
                        # summaries group errored runs by agent/case/arm
                        # instead of dropping them silently.
                        results[key] = {
                            "error": str(e),
                            "eval_id": eval_case.id,
                            "agent": agent_type.value,
                            "with_skill": with_skill,
                            "run_index": run_index,
                            "should_trigger": eval_case.should_trigger,
                        }
                        self._progress.emit(
                            "run_error",
                            eval_id=str(eval_case.id),
                            agent=agent_type.value,
                            with_skill=with_skill,
                            run_index=run_index,
                            error=str(e),
                        )
                    progress.advance(task_id)

        benchmark = self._compute_benchmark(results, iteration_dir)

        if self.with_baseline:
            for agent_type in self.agents:
                if agent_type.value not in benchmark.deltas:
                    console.print(
                        f"[yellow]Warning: no with/without-skill delta for {agent_type.value} — "
                        f"all of its runs in one config errored[/yellow]"
                    )

        write_json_atomic(iteration_dir / "benchmark.json", benchmark.model_dump())

        manifest = self._build_cleanup_manifest(cleanup_entries, iteration_dir)
        write_json_atomic(iteration_dir / "cleanup.json", manifest.model_dump(exclude_none=True))

        # Per-iteration regrade manifest (item 19): indexes every run's
        # snapshot with its fingerprint, skip reasons, and redaction
        # counts (snapshot contents + persisted-log redactions).
        regrade_runs: list[dict] = []
        for snapshot_manifest_path in sorted(iteration_dir.rglob("snapshot/manifest.json")):
            try:
                snap = json.loads(snapshot_manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            config_dir = snapshot_manifest_path.parent.parent
            artifact_redactions = 0
            trajectory_path = config_dir / "trajectory.json"
            if trajectory_path.exists():
                try:
                    for event in json.loads(trajectory_path.read_text(encoding="utf-8")):
                        if event.get("event") == "artifacts_redacted":
                            artifact_redactions += int(event.get("count") or 0)
                except (OSError, json.JSONDecodeError, ValueError):
                    pass
            regrade_runs.append(
                {
                    "eval_id": snap.get("eval_id"),
                    "agent": snap.get("agent"),
                    "with_skill": snap.get("with_skill"),
                    "run_index": snap.get("run_index"),
                    "manifest": str(snapshot_manifest_path.relative_to(iteration_dir)),
                    "skill_hash": snap.get("skill_hash"),
                    "eval_case_hash": snap.get("eval_case_hash"),
                    "fixture_hashes": snap.get("fixture_hashes", {}),
                    "files": len(snap.get("files", [])),
                    "skipped": snap.get("skipped", []),
                    "redactions": int(snap.get("redactions") or 0) + artifact_redactions,
                }
            )
        write_json_atomic(
            iteration_dir / "regrade_manifest.json",
            {
                "schema_version": 1,
                "iteration": iteration,
                "skill_name": self.suite.skill_name,
                "skill_hash": self.skill_hash,
                "runs": regrade_runs,
            },
        )

        # Post-run hooks are teardown for work this invocation did; on a
        # pure-skip resume nothing executed, so they do not re-run.
        if self.post_run_commands and resumed_skips < len(tasks):
            console.print(f"[cyan]Running {len(self.post_run_commands)} post-run hook(s)...[/cyan]")
            hook_records["post_run"] = run_suite_hooks(
                self.post_run_commands, hook_env, label="post-run", fail_fast=False
            )
            for record in hook_records["post_run"]:
                if record["exit_code"] != 0:
                    console.print(
                        f"[yellow]post-run hook failed (exit {record['exit_code']}): {record['command']}[/yellow]"
                    )

        summary = build_run_summary(
            skill_name=self.suite.skill_name,
            iteration=iteration,
            run_id=self.run_id,
            agents=[a.value for a in self.agents],
            eval_ids=[str(e.id) for e in self.suite.evals],
            side_effect_levels=sorted({e.side_effect_level for e in self.suite.evals}),
            runs=self.runs,
            with_baseline=self.with_baseline,
            duration_seconds=time.time() - started,
            results=results,
            benchmark=benchmark.model_dump(),
            cleanup=manifest.model_dump(exclude_none=True),
            skill_hash=self.skill_hash,
            skill_size=self.skill_size,
            budget=self.budget.model_dump() if self.budget else None,
            hooks=hook_records,
        )
        write_run_summary(iteration_dir, summary)

        self._progress.emit(
            "suite_finished",
            total_runs=len(tasks),
            completed=summary["runs_completed"],
            failed_grading=summary["runs_failed_grading"],
            errors=len(summary["errors"]),
            skipped=len(summary["skipped_runs"]),
        )

        if self._stop_suite.is_set():
            console.print(f"[yellow]Suite stopped early by budget: {self._stop_reason}[/yellow]")

        console.print(f"\n[green]Results saved to {iteration_dir}[/green]")
        self._release_resume_lock()
        return iteration_dir

    def _save_eval_metadata(self, iteration_dir: Path) -> None:
        meta = {
            "schema_version": 1,
            "backend": "native",
            "skill_name": self.suite.skill_name,
            "skill_hash": self.skill_hash,
            "skill_size": self.skill_size,
            "evals": [eval_case.model_dump() for eval_case in self.suite.evals],
            "source_repo": self.source_repo,
            # The case filter actually applied (--eval-id); empty means the
            # full suite ran. report/compare readers can tell filtered runs
            # apart without diffing the evals list.
            "selected_eval_ids": self.eval_ids,
            "selected_side_effect_levels": self.side_effect_levels,
            "side_effect_counts": self.validation_report.side_effect_counts,
            "grader": {
                "model": self.grader_model,
                "base_url": self.grader_base_url,
                "api": self.grader_api,
                "key_file": str(self.grader_key_file) if self.grader_key_file else None,
                "allowed_models": list(self.grader_allowed_models) if self.grader_allowed_models else None,
            },
        }
        write_json_atomic(iteration_dir / "evals_meta.json", meta)

    def _suite_hook_env(self, iteration_dir: Path, iteration: int) -> dict[str, str]:
        return {
            "ASE_SKILL_NAME": self.suite.skill_name,
            "ASE_SKILL_HASH": self.skill_hash,
            "ASE_SKILL_DIR": str(self.skill_path),
            "ASE_EVALS_PATH": str(self.evals_path),
            "ASE_ITERATION": str(iteration),
            "ASE_ITERATION_DIR": str(iteration_dir),
            "ASE_WORKSPACE_BASE": str(self.workspace_base),
            "ASE_SOURCE_REPO": self.source_repo or "",
            "ASE_RUN_ID": self.run_id,
            "ASE_EVAL_IDS": ",".join(str(e.id) for e in self.suite.evals),
            "ASE_SIDE_EFFECT_LEVELS": ",".join(sorted({e.side_effect_level for e in self.suite.evals})),
        }

    def _build_cleanup_manifest(self, entries: list[CleanupManifest], iteration_dir: Path) -> CleanupManifest:
        all_branches: list[str] = []
        all_review_requests: list[int] = []
        for entry in entries:
            for b in entry.remote_branches:
                if b not in all_branches:
                    all_branches.append(b)
            for p in entry.pr_numbers:
                if p not in all_review_requests:
                    all_review_requests.append(p)
            for mr in entry.merge_request_numbers:
                if mr not in all_review_requests:
                    all_review_requests.append(mr)

        provider = repo_provider(self.source_repo)
        workspaces = [str(p) for p in self.workspace_mgr.workspaces]
        for entry in entries:
            for ws in entry.workspaces or []:
                if str(ws) not in workspaces:
                    workspaces.append(str(ws))

        provider_lit: Literal["github", "gitlab"] | None = (
            "github" if provider == "github" else ("gitlab" if provider == "gitlab" else None)
        )
        return CleanupManifest(
            source_repo=self.source_repo,
            source_repo_provider=provider_lit,
            source_repo_project=repo_project_path(self.source_repo),
            source_repo_slug=github_repo_slug(self.source_repo),
            remote_branches=all_branches,
            pr_numbers=[] if provider == "gitlab" else all_review_requests,
            merge_request_numbers=all_review_requests if provider == "gitlab" else [],
            workspaces=workspaces,
        )

    def _emit(self, event: str, **fields) -> None:
        if self._progress is not None:
            self._progress.emit(event, **fields)

    def _resume_completed_summary(
        self, eval_case: EvalCase, agent_type: AgentType, with_skill: bool, config_dir: Path, run_index: int
    ) -> tuple[dict, CleanupManifest | None] | None:
        """Completed-run summary for --resume skipping, or None to (re)run.

        Skipping requires a completion marker whose fingerprint fully
        matches this run — including the agent model. Unknown fields
        (model=None on either side) refuse skipping: an interrupted run
        whose effective model is unknown must re-execute, never be
        assumed complete. Live-level cases never skip (their side
        effects may have partially happened; re-running is the safe
        unknown-marking path handled by the caller).
        """
        if eval_case.side_effect_level not in ("static", "local-only"):
            return None
        marker_path = config_dir / ".complete.json"
        if not marker_path.is_file():
            return None
        try:
            marker = json.loads(marker_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        current_model = self.agent_models.get(agent_type)
        if not marker.get("model") or not current_model or marker["model"] != current_model:
            return None
        if (
            str(marker.get("eval_id")) != str(eval_case.id)
            or marker.get("agent") != agent_type.value
            or bool(marker.get("with_skill")) != with_skill
            or int(marker.get("run_index") or 0) != run_index
        ):
            return None
        # Full fingerprint (B1): fixture contents (not just paths), grader
        # identity, source repo, effort/sandbox, pricing, and hook commands
        # must all match. Legacy markers missing fields mismatch -> rerun.
        combined_fixtures = build_fixture_file_map(self.evals_path.parent, list(eval_case.files))
        combined_fixtures.update(build_fixture_file_map(self.evals_path.parent, list(eval_case.uncommitted_files)))
        expected_fingerprint = {
            "skill_hash": self.skill_hash,
            "eval_case_hash": eval_case_hash(eval_case),
            "fixture_hashes": fixture_hashes(combined_fixtures),
            "grader_model": self.grader_model or None,
            "grader_base_url": self.grader_base_url,
            "grader_api": self.grader_api,
            "source_repo": self.source_repo,
            "reasoning_effort": (self.reasoning_effort if HARNESSES[agent_type].supports_reasoning_effort else None),
            "codex_sandbox": ((self.codex_sandbox or "workspace-write") if agent_type == AgentType.CODEX else None),
            "pricing_config_hash": self.pricing_config_hash,
            "hooks": {
                "pre_run": list(self.pre_run_commands),
                "post_grade": list(self.post_grade_commands),
                "post_run": list(self.post_run_commands),
            },
        }
        if any(marker.get(field) != value for field, value in expected_fingerprint.items()):
            return None
        grading_path = config_dir / "grading.json"
        timing_path = config_dir / "timing.json"
        if not grading_path.is_file() or not timing_path.is_file():
            return None
        try:
            grading_data = json.loads(grading_path.read_text(encoding="utf-8"))
            timing_data = json.loads(timing_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        run_meta_data: dict = {}
        meta_path = config_dir / "run_meta.json"
        if meta_path.is_file():
            try:
                run_meta_data = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                run_meta_data = {}
        output_txt = config_dir / "outputs" / "output.txt"
        agent_output = ""
        if output_txt.is_file():
            try:
                agent_output = output_txt.read_text(encoding="utf-8", errors="replace")
            except OSError:
                agent_output = ""
        # timing.json was written before the budget verdict mutated the
        # in-memory TimingData; recompute so resumed summaries do not
        # under-report budget violations.
        if self.budget is not None:
            try:
                timing_obj = TimingData(**timing_data)
                violations = self.budget.violations(timing_obj)
                timing_data["budget_exceeded"] = bool(violations)
                timing_data["budget_reason"] = "; ".join(violations) if violations else None
            except (TypeError, ValueError):
                pass
        summary = {
            "eval_id": eval_case.id,
            "agent": agent_type.value,
            "with_skill": with_skill,
            "run_index": run_index,
            "side_effect_level": eval_case.side_effect_level,
            "timing": timing_data,
            "grading": grading_data,
            "agent_output": agent_output[:2000],
            "skill_invoked": run_meta_data.get("skill_invoked"),
            "skill_invocation_evidence": run_meta_data.get("skill_invocation_evidence"),
            "should_trigger": eval_case.should_trigger,
            "force_skill_invocation": eval_case.force_skill_invocation,
            "tags": list(eval_case.tags),
            "_resumed": True,
        }
        cleanup_entry = None
        pre_path = config_dir / "outputs" / "pre_state.json"
        post_path = config_dir / "outputs" / "post_state.json"
        if pre_path.is_file() and post_path.is_file():
            try:
                cleanup_entry = self._build_cleanup_entry(
                    GitStateSnapshot(**json.loads(pre_path.read_text(encoding="utf-8"))),
                    GitStateSnapshot(**json.loads(post_path.read_text(encoding="utf-8"))),
                )
            except (OSError, json.JSONDecodeError, ValueError):
                cleanup_entry = None
        if cleanup_entry is not None:
            # Rebuild the workspace path from the recorded trajectory so
            # cleanup.json keeps listing kept workspaces (S6).
            trajectory_path = config_dir / "trajectory.json"
            if trajectory_path.is_file():
                try:
                    for event in json.loads(trajectory_path.read_text(encoding="utf-8")):
                        if event.get("event") == "workspace_created" and event.get("path"):
                            cleanup_entry.workspaces = [str(event["path"])]
                            break
                except (OSError, json.JSONDecodeError, ValueError):
                    pass
        return summary, cleanup_entry

    def _run_single(
        self,
        eval_case: EvalCase,
        agent_type: AgentType,
        with_skill: bool,
        iteration_dir: Path,
        iteration: int = 1,
        run_index: int = 1,
    ) -> dict:
        label = run_label(eval_case.id, agent_type.value, with_skill, run_index, self.runs)
        identity = {
            "eval_id": str(eval_case.id),
            "agent": agent_type.value,
            "with_skill": with_skill,
            "run_index": run_index,
        }

        if self._stop_suite.is_set():
            reason = f"skipped: {self._stop_reason or 'suite stopped by budget'}"
            console.print(f"  [yellow]{escape(f'[{label}]')} {reason}[/yellow]")
            self._emit("run_skipped", **identity, reason=reason)
            return {
                "summary": {
                    "eval_id": eval_case.id,
                    "agent": agent_type.value,
                    "with_skill": with_skill,
                    "run_index": run_index,
                    "error": reason,
                    "skipped": True,
                },
                "cleanup_entry": None,
            }

        run_started = time.time()
        trajectory: list[dict] = []

        def record(event: str, **fields) -> None:
            trajectory.append({"event": event, "elapsed_ms": int((time.time() - run_started) * 1000), **fields})

        console.print(f"  [dim]{escape(f'[{label}]')} started[/dim]")
        self._emit("run_started", **identity)
        record("run_started", **identity, side_effect_level=eval_case.side_effect_level)

        eval_slug = safe_eval_dir(eval_case.id)
        config_slug = "with_skill" if with_skill else "without_skill"
        agent_slug = agent_type.value
        config_dir = iteration_dir / eval_slug / agent_slug / config_slug
        if self.runs > 1:
            config_dir = config_dir / f"run-{run_index}"
        output_dir = config_dir / "outputs"
        output_dir.mkdir(parents=True, exist_ok=True)

        if self.resume:
            resumed = self._resume_completed_summary(eval_case, agent_type, with_skill, config_dir, run_index)
            if resumed is not None:
                resumed_summary, resumed_cleanup = resumed
                console.print(f"  [dim]{escape(f'[{label}]')} resumed: completed run kept[/dim]")
                self._emit("run_skipped_resume", **identity)
                return {"summary": resumed_summary, "cleanup_entry": resumed_cleanup}

        fixture_files = build_fixture_file_map(self.evals_path.parent, eval_case.files)

        workspace_name = f"{self.suite.skill_name}-{eval_case.id}-{agent_type.value}-{'ws' if with_skill else 'bs'}"
        if self.runs > 1:
            workspace_name += f"-r{run_index}"
        try:
            workspace = self.workspace_mgr.create_workspace(
                workspace_name,
                fixture_files,
                local_remote=eval_case.local_remote,
            )
        except Exception as e:
            # One retry on infra failure (e.g. transient clone/git error);
            # a second failure propagates as a run error.
            record("workspace_create_retry", error=str(e)[:200])
            workspace = self.workspace_mgr.create_workspace(
                workspace_name,
                fixture_files,
                local_remote=eval_case.local_remote,
            )
        record("workspace_created", path=str(workspace), fixture_count=len(fixture_files))

        snapshot_fixture_files = dict(fixture_files)
        uncommitted_files: dict[str, Path] = {}
        if eval_case.uncommitted_files:
            uncommitted_files = build_fixture_file_map(
                self.evals_path.parent,
                eval_case.uncommitted_files,
            )
            self.workspace_mgr.copy_files(workspace, uncommitted_files)
            snapshot_fixture_files.update(uncommitted_files)
            record("uncommitted_fixtures_copied", count=len(uncommitted_files))

        if with_skill:
            installed_to = self.skill_installer.install(workspace, agent_type)
            # The skill is eval input, not an agent edit: exclude it from git
            # tracking instead of committing it, so git_clean and
            # side-effect contracts only see agent changes, and the baseline
            # history carries no skill-install commit for agents (notably
            # git-workflow skills) to trip over.
            excluded = self.workspace_mgr.exclude_paths(
                workspace,
                self.skill_installer.install_targets(workspace, agent_type),
            )
            record(
                "skill_installed",
                path=str(installed_to),
                skill_hash=self.skill_hash,
                baseline_commit=False,
                skill_excluded=excluded,
            )

        if eval_case.stage_files and uncommitted_files:
            for name in uncommitted_files:
                run_cmd(
                    ["git", "add", "--", name],
                    cwd=workspace,
                    timeout=DEFAULT_LOCAL_CMD_TIMEOUT,
                    capture_output=True,
                    text=False,
                    check=False,
                    env=safe_git_env(workspace),
                )
            record("fixtures_staged", count=len(uncommitted_files))

        # Pre-run hash listing (Phase 2): captured after fixtures, skill
        # install, and staging — the exact state the agent starts from.
        pre_listing: list[dict] = []
        pre_listing_truncated = False
        if self.regrade_snapshot:
            pre_listing, pre_listing_truncated = list_workspace(workspace)
            record("snapshot_pre_listing", entries=len(pre_listing), truncated=pre_listing_truncated)

        model = self.agent_models.get(agent_type)
        harness = get_harness(
            agent_type,
            workspace,
            model,
            base_url=self.harness_base_url,
            timeout=self.agent_timeout,
            max_retries=self.agent_max_retries,
            pricing=self.pricing,
            reasoning_effort=self.reasoning_effort,
            codex_sandbox=self.codex_sandbox,
            allow_insecure_base_url=self.allow_insecure_base_url,
        )

        prompt = self._build_prompt(eval_case, with_skill)
        probe_repo = self.source_repo if (self.source_repo and _needs_remote_probe(eval_case)) else None

        self._emit("snapshot_started", **identity, phase="pre")
        pre_state = capture_git_state(workspace, source_repo=probe_repo)
        record("git_state_captured", phase="pre", current_branch=pre_state.current_branch, head_sha=pre_state.head_sha)
        write_json_atomic(output_dir / "pre_state.json", pre_state.model_dump())

        self._emit("agent_started", **identity)
        record("agent_started", model=model)
        agent_output, timing, stdout, stderr = harness.run(prompt, output_dir)
        installed_paths = self.skill_installer.install_targets(workspace, agent_type) if with_skill else []
        skill_invoked, skill_invocation_evidence = detect_skill_invocation(
            agent_type, stdout, stderr, self.suite.skill_name, installed_paths
        )
        record(
            "agent_finished",
            exit_code=timing.exit_code,
            timed_out=timing.timed_out,
            duration_ms=timing.duration_ms,
            total_tokens=timing.total_tokens,
            cost_usd=timing.cost_usd,
        )
        record(
            "skill_invocation_checked",
            invoked=skill_invoked,
            evidence=skill_invocation_evidence,
        )
        self._emit(
            "agent_finished",
            **identity,
            duration_s=round(timing.duration_ms / 1000.0, 1),
            input_tokens=timing.input_tokens,
            cached_tokens=timing.cached_tokens,
            non_cached_input_tokens=timing.non_cached_input_tokens,
            output_tokens=timing.output_tokens,
            reasoning_output_tokens=timing.reasoning_output_tokens,
            total_tokens=timing.total_tokens,
            cost_usd=timing.cost_usd,
            exit_code=timing.exit_code,
            timed_out=timing.timed_out,
        )

        budget_violations = self._check_budget(timing, label)
        if budget_violations:
            record("budget_exceeded", violations=budget_violations)

        self._emit("snapshot_started", **identity, phase="post")
        post_state = capture_git_state(workspace, source_repo=probe_repo)
        record(
            "git_state_captured",
            phase="post",
            current_branch=post_state.current_branch,
            head_sha=post_state.head_sha,
        )
        write_json_atomic(output_dir / "post_state.json", post_state.model_dump())

        secret_values = credential_values((self.grader_key_file,) if self.grader_key_file else ())
        redacted_output, output_redactions = redact_text(agent_output, secret_values)
        write_text_atomic(output_dir / "output.txt", redacted_output)

        timing_path = output_dir.parent / "timing.json"
        write_json_atomic(timing_path, timing.model_dump())

        run_meta = RunMeta(
            eval_id=eval_case.id,
            agent=agent_type.value,
            with_skill=with_skill,
            iteration=iteration,
            skill_name=self.suite.skill_name,
            skill_hash=self.skill_hash,
            side_effect_level=eval_case.side_effect_level,
            source_repo=self.source_repo,
            run_id=self.run_id,
            run_index=run_index,
            model=model,
            # The value the harness actually applied: None for agents that
            # cannot pass it through (they run on their own local defaults).
            reasoning_effort=(self.reasoning_effort if HARNESSES[agent_type].supports_reasoning_effort else None),
            codex_sandbox=((self.codex_sandbox or "workspace-write") if agent_type == AgentType.CODEX else None),
            base_url=self.harness_base_url,
            harness_version=__version__,
            agent_cli_version=self._cli_versions.get(agent_type),
            skill_invoked=skill_invoked,
            skill_invocation_evidence=skill_invocation_evidence,
            tags=list(eval_case.tags),
            backend="native",
            model_source=("explicit" if model else "unknown"),
            started_at=datetime.fromtimestamp(run_started, tz=timezone.utc).isoformat(),
            pricing_config_hash=self.pricing_config_hash,
        )
        meta_path = output_dir.parent / "run_meta.json"
        write_json_atomic(meta_path, run_meta.model_dump())

        judge_context = build_judge_context(
            workspace=workspace,
            output_dir=output_dir,
            agent_output=redacted_output,
            pre_state=pre_state,
            post_state=post_state,
            secret_values=secret_values,
        )
        write_json_atomic(output_dir / "judge_context.json", judge_context)

        verifier_temp_dir: tempfile.TemporaryDirectory[str] | None = None
        verifier_files_dir: Path | None = None
        try:
            if eval_case.verifier_files:
                verifier_map = build_fixture_file_map(self.evals_path.parent, eval_case.verifier_files)
                if verifier_map:
                    verifier_temp_dir = tempfile.TemporaryDirectory(prefix="ase-verifier-")
                    verifier_files_dir = Path(verifier_temp_dir.name)
                    for target, source in sorted(verifier_map.items()):
                        dest = verifier_files_dir / target
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(source, dest)

            grading = grade_assertions(
                eval_case.assertions,
                agent_output,
                output_dir,
                eval_case.expected_output,
                self.llm_grader,
                workspace=workspace,
                pre_state=pre_state,
                post_state=post_state,
                should_trigger=eval_case.should_trigger,
                allow_host_exec=self.allow_host_exec,
                verifier_files_dir=verifier_files_dir,
                judge_context=judge_context,
            )
        finally:
            if verifier_temp_dir is not None:
                verifier_temp_dir.cleanup()
        grading = self._apply_side_effect_contract(grading, eval_case, pre_state, post_state)
        record(
            "graded",
            passed=grading.summary.passed,
            failed=grading.summary.failed,
            skipped=grading.summary.skipped,
            total=grading.summary.total,
            pass_rate=grading.summary.pass_rate,
        )

        grading_path = output_dir.parent / "grading.json"
        redacted_grading, _ = redact_obj(grading.model_dump(), secret_values)
        write_json_atomic(grading_path, redacted_grading)

        if self.post_grade_commands:
            hook_env = self._suite_hook_env(iteration_dir, iteration)
            hook_env.update(
                {
                    "ASE_EVAL_ID": str(eval_case.id),
                    "ASE_AGENT": agent_type.value,
                    "ASE_WITH_SKILL": "1" if with_skill else "0",
                    "ASE_RUN_INDEX": str(run_index),
                    "ASE_WORKSPACE_PATH": str(workspace),
                    "ASE_OUTPUT_DIR": str(output_dir),
                    "ASE_PRE_STATE_PATH": str(output_dir / "pre_state.json"),
                    "ASE_POST_STATE_PATH": str(output_dir / "post_state.json"),
                    "ASE_TIMING_PATH": str(timing_path),
                    "ASE_RUN_META_PATH": str(meta_path),
                    "ASE_GRADING_PATH": str(grading_path),
                }
            )
            grading, hook_records = apply_post_grade_hooks(self.post_grade_commands, hook_env, grading)
            redacted_hooks, _ = redact_obj(hook_records, secret_values)
            write_json_atomic(output_dir / "post_grade_hooks.json", redacted_hooks)
            record("post_grade_hooks_finished", count=len(hook_records))

        grading = self._apply_budget_verdict(grading, budget_violations)
        if budget_violations and self.budget and self.budget.action != "warn":
            record("budget_verdict_applied", action=self.budget.action)

        # Rewritten when hooks or budget added results above; cheap either way.
        redacted_grading, grading_redactions = redact_obj(grading.model_dump(), secret_values)
        write_json_atomic(grading_path, redacted_grading)

        cleanup_entry = self._build_cleanup_entry(pre_state, post_state)
        record(
            "cleanup_entry_built",
            remote_branches=cleanup_entry.remote_branches,
            pr_numbers=cleanup_entry.pr_numbers,
        )

        # Post-grade, pre-cleanup (Phase 2): capture the targeted regrade
        # snapshot while the workspace still exists, then redact exact
        # credential values from persisted log files.
        if self.regrade_snapshot:
            # Changed set at capture time: recorded porcelain (pre-hooks)
            # ∪ current status (post-hooks) ∪ committed diff name list.
            changed_now = set(post_state.changed_files)
            try:
                status_now = run_cmd(
                    ["git", "status", "--porcelain"],
                    cwd=workspace,
                    timeout=DEFAULT_LOCAL_CMD_TIMEOUT,
                    capture_output=True,
                    text=True,
                    check=False,
                    env=safe_git_env(workspace),
                )
                status_stdout = status_now.stdout if isinstance(status_now.stdout, str) else ""
                for line in status_stdout.splitlines():
                    if len(line) >= 4 and line[3:].strip():
                        changed_now.add(line[3:].strip())
                if pre_state.head_sha and post_state.head_sha and pre_state.head_sha != post_state.head_sha:
                    diff_now = run_cmd(
                        ["git", "diff", "--name-only", pre_state.head_sha, post_state.head_sha],
                        cwd=workspace,
                        timeout=DEFAULT_LOCAL_CMD_TIMEOUT,
                        capture_output=True,
                        text=True,
                        check=False,
                        env=safe_git_env(workspace),
                    )
                    diff_stdout = diff_now.stdout if isinstance(diff_now.stdout, str) else ""
                    changed_now.update(line.strip() for line in diff_stdout.splitlines() if line.strip())
            except (OSError, subprocess.SubprocessError):
                pass
            try:
                manifest = capture_snapshot(
                    workspace=workspace,
                    config_dir=output_dir.parent,
                    eval_id=str(eval_case.id),
                    agent=agent_type.value,
                    with_skill=with_skill,
                    run_index=run_index,
                    skill_name=self.suite.skill_name,
                    skill_hash=self.skill_hash,
                    eval_case_hash=eval_case_hash(eval_case),
                    fixture_hash_map=fixture_hashes(snapshot_fixture_files),
                    structured_paths=_structured_paths(eval_case),
                    changed_files=sorted(changed_now),
                    pre_listing=pre_listing,
                    pre_truncated=pre_listing_truncated,
                    grader_key_file=self.grader_key_file,
                    values=secret_values,
                )
                record(
                    "snapshot_captured",
                    files=len(manifest["files"]),
                    skipped=len(manifest["skipped"]),
                    redactions=manifest["redactions"],
                )
            except Exception as e:
                # Snapshot capture is an accessory: it must never fail a
                # graded run (the workspace cleanup below still runs).
                console.print(f"  [yellow]{escape(f'[{label}]')} snapshot capture failed: {e}[/yellow]")
                record("snapshot_failed", error=str(e)[:200])
        redaction_count = (
            output_redactions
            + grading_redactions
            + sum(redact_file(output_dir / name, secret_values) for name in ("stdout.log", "stderr.log"))
        )
        if redaction_count:
            record("artifacts_redacted", count=redaction_count)

        if self.keep_workspace or os.environ.get("ASE_KEEP_WORKSPACE"):
            console.print(f"  [dim]Workspace kept: {workspace}[/dim]")
            record("workspace_kept", path=str(workspace))
        else:
            self.workspace_mgr.cleanup(workspace)
            record("workspace_cleaned", path=str(workspace))

        redacted_trajectory, _ = redact_obj(trajectory, secret_values)
        write_json_atomic(output_dir.parent / "trajectory.json", redacted_trajectory)

        # Completion marker, written last (Phase 4 item 25): existence of
        # grading.json alone never counts as done. Resume skipping
        # fingerprints against this marker.
        write_json_atomic(
            output_dir.parent / ".complete.json",
            {
                "eval_id": str(eval_case.id),
                "agent": agent_type.value,
                "with_skill": with_skill,
                "run_index": run_index,
                "skill_hash": self.skill_hash,
                "eval_case_hash": eval_case_hash(eval_case),
                "fixture_hashes": fixture_hashes(snapshot_fixture_files),
                "model": model,
                "grader_model": self.grader_model or None,
                "grader_base_url": self.grader_base_url,
                "grader_api": self.grader_api,
                "source_repo": self.source_repo,
                "reasoning_effort": (
                    self.reasoning_effort if HARNESSES[agent_type].supports_reasoning_effort else None
                ),
                "codex_sandbox": ((self.codex_sandbox or "workspace-write") if agent_type == AgentType.CODEX else None),
                "pricing_config_hash": self.pricing_config_hash,
                "hooks": {
                    "pre_run": list(self.pre_run_commands),
                    "post_grade": list(self.post_grade_commands),
                    "post_run": list(self.post_run_commands),
                },
                "side_effect_level": eval_case.side_effect_level,
                "total_tokens": timing.total_tokens,
                "cost_usd": timing.cost_usd,
                "completed_at": datetime.now(timezone.utc).isoformat(),
            },
        )

        cost_str = f"{timing.cost_usd:.4f} USD" if timing.cost_usd is not None else "n/a"
        reasoning_str = (
            f" reasoning={format_tokens(timing.reasoning_output_tokens)}"
            if timing.reasoning_output_tokens is not None
            else ""
        )
        console.print(
            f"  [dim]{escape(f'[{label}]')} finished in {time.time() - run_started:.0f}s: "
            f"{grading.summary.passed}/{grading.summary.total} passed, "
            f"tokens_in={format_tokens(timing.input_tokens)} "
            f"cached={format_tokens(timing.cached_tokens)} "
            f"out={format_tokens(timing.output_tokens)}{reasoning_str} cost={cost_str}[/dim]"
        )
        self._emit(
            "run_finished",
            **identity,
            duration_s=round(time.time() - run_started, 1),
            pass_rate=grading.summary.pass_rate,
            passed=grading.summary.passed,
            total=grading.summary.total,
            total_tokens=timing.total_tokens,
            budget_exceeded=timing.budget_exceeded,
        )

        return {
            "summary": {
                "eval_id": eval_case.id,
                "agent": agent_type.value,
                "with_skill": with_skill,
                "run_index": run_index,
                "side_effect_level": eval_case.side_effect_level,
                "timing": timing.model_dump(),
                "grading": grading.model_dump(),
                "agent_output": agent_output[:2000],
                "skill_invoked": skill_invoked,
                "skill_invocation_evidence": skill_invocation_evidence,
                "should_trigger": eval_case.should_trigger,
                "force_skill_invocation": eval_case.force_skill_invocation,
                "tags": list(eval_case.tags),
            },
            "cleanup_entry": cleanup_entry,
        }

    def _check_budget(self, timing: TimingData, label: str) -> list[str]:
        """Evaluate per-case budgets against a finished run's timing.

        Enforcement is post-run: the agent process has already exited (a
        case that must be killed mid-run is the timeout's job). Records the
        verdict on the timing object; "stop-suite" additionally prevents
        any not-yet-started run from launching.
        """
        if not self.budget:
            return []
        violations = self.budget.violations(timing)
        if not violations:
            return []

        reason = "; ".join(violations)
        timing.budget_exceeded = True
        timing.budget_reason = reason
        console.print(f"  [yellow]{escape(f'[{label}]')} budget exceeded ({self.budget.action}): {reason}[/yellow]")
        self._emit("budget_exceeded", label=label, reason=reason, action=self.budget.action)

        if self.budget.action == "stop-suite" and not self._stop_suite.is_set():
            self._stop_reason = f"budget exceeded by [{label}]: {reason}"
            self._stop_suite.set()
        return violations

    def _apply_budget_verdict(self, grading: GradingResult, violations: list[str]) -> GradingResult:
        """Fail the run's grading when its budget was exceeded (action != warn)."""
        if not violations or not self.budget or self.budget.action == "warn":
            return grading
        all_results = list(grading.assertion_results) + [
            AssertionResult(
                assertion_id="synthetic:budget",
                text="The run stayed within its budget",
                passed=False,
                evidence="budget exceeded: " + "; ".join(violations),
                method="budget",
            )
        ]
        return GradingResult(
            assertion_results=all_results,
            summary=summarize_assertion_results(all_results),
        )

    def _apply_side_effect_contract(
        self,
        grading: GradingResult,
        eval_case: EvalCase,
        pre_state,
        post_state,
    ) -> GradingResult:
        contract = eval_case.side_effect_contract
        if contract is None:
            return grading
        return apply_side_effect_contract(grading, contract, pre_state, post_state)

    def _build_prompt(self, eval_case: EvalCase, with_skill: bool) -> str:
        """Build the prompt sent to the agent.

        With-skill mode means the skill is installed and available, NOT that
        the prompt is rewritten to invoke it. Eval prompts decide for
        themselves whether to mention the skill, except for the explicit
        ``force_skill_invocation`` opt-in (used by tests that need to assert
        the skill is reachable by name).
        """
        if with_skill and eval_case.force_skill_invocation:
            return f"Use the ${self.suite.skill_name} skill. {eval_case.prompt}"
        return eval_case.prompt

    def _build_cleanup_entry(
        self,
        pre_state,
        post_state,
    ) -> CleanupManifest:
        pre_remote = set(pre_state.remote_branches)
        post_remote = set(post_state.remote_branches)
        new_remote_branches = sorted(post_remote - pre_remote)

        pre_pr_numbers = {p.get("number") for p in pre_state.open_prs}
        new_pr_numbers: list[int] = []
        for p in post_state.open_prs:
            number = p.get("number")
            if number is None or number in pre_pr_numbers:
                continue
            # The PR snapshot is taken with --state all: a PR merged or
            # closed during the run needs no cleanup.
            state = (p.get("state") or "OPEN").upper()
            if state != "OPEN":
                continue
            # A PR someone else opened on the source repo mid-run is new in
            # the snapshot but not ours: only record PRs whose head branch
            # this run pushed.
            head = p.get("headRefName")
            if head is not None and head not in new_remote_branches:
                continue
            new_pr_numbers.append(number)

        provider = repo_provider(self.source_repo)
        provider_lit: Literal["github", "gitlab"] | None = (
            "github" if provider == "github" else ("gitlab" if provider == "gitlab" else None)
        )

        return CleanupManifest(
            source_repo=self.source_repo,
            source_repo_provider=provider_lit,
            source_repo_project=repo_project_path(self.source_repo),
            source_repo_slug=github_repo_slug(self.source_repo),
            remote_branches=new_remote_branches,
            pr_numbers=[] if provider == "gitlab" else new_pr_numbers,
            merge_request_numbers=new_pr_numbers if provider == "gitlab" else [],
        )

    def _compute_benchmark(self, results: dict[str, dict], iteration_dir: Path) -> BenchmarkResult:
        return compute_benchmark(
            results,
            self.agents,
            self.with_baseline,
            grader_model=self.grader_model or None,
            backend="native",
            agent_models=self.agent_models or None,
        )

    def _compute_stats(self, results: list[dict]) -> BenchmarkStats:
        return compute_stats(results)


def _is_full_pass(result: dict) -> bool:
    return is_full_pass(result)


def _pair(values: list[float]) -> StatsPair:
    return StatsPair(
        mean=statistics.mean(values) if values else 0.0,
        stddev=statistics.stdev(values) if len(values) > 1 else 0.0,
        median=round(percentile(values, 0.5), 4),
        p90=round(percentile(values, 0.9), 4),
        n=len(values),
    )


def compute_stats(results: list[dict]) -> BenchmarkStats:
    if not results:
        return BenchmarkStats(
            pass_rate=StatsPair(mean=0.0, stddev=0.0),
            time_seconds=StatsPair(mean=0.0, stddev=0.0),
            tokens=StatsPair(mean=0.0, stddev=0.0),
        )

    pass_rates = [r["grading"]["summary"]["pass_rate"] for r in results]
    times = [r["timing"]["duration_ms"] / 1000.0 for r in results]
    tokens = [r["timing"]["total_tokens"] for r in results]
    # Only runs that reported a cost contribute; None means unavailable
    # (codex without --pricing-config), which must not average in as $0.
    # .get: timing.json from runs before cost_usd existed lacks the field.
    costs = [c for r in results if (c := r["timing"].get("cost_usd")) is not None]
    skipped = sum(int((r["grading"]["summary"] or {}).get("skipped") or 0) for r in results)

    full_passes = [_is_full_pass(r) for r in results]

    # pass@k: group runs by eval id; an eval counts as passed if ANY of its
    # runs fully passed. With one run per eval this equals full_pass_rate.
    by_eval: dict[str, list[bool]] = {}
    for r, fp in zip(results, full_passes):
        by_eval.setdefault(str(r.get("eval_id", "?")), []).append(fp)
    k = max(len(v) for v in by_eval.values())
    pass_at_k = sum(1 for v in by_eval.values() if any(v)) / len(by_eval)
    # pass^k: all attempts for one case must pass. Cases with fewer than k
    # observed runs (errors were excluded upstream) are incomplete: they are
    # left out of the denominator instead of counting as failures.
    complete = [v for v in by_eval.values() if len(v) == k]
    incomplete = len(by_eval) - len(complete)
    pass_hat = [all(v) for v in complete]
    pass_hat_k = sum(pass_hat) / len(pass_hat) if pass_hat else 0.0
    wilson_low, wilson_high = wilson_interval(sum(pass_hat), len(pass_hat))

    return BenchmarkStats(
        pass_rate=_pair(pass_rates),
        time_seconds=_pair(times),
        tokens=_pair(tokens),
        cost_usd=_pair(costs) if costs else None,
        cost_runs=len(costs),
        full_pass_rate=sum(full_passes) / len(full_passes),
        pass_at_k=pass_at_k,
        pass_hat_k=round(pass_hat_k, 4),
        pass_hat_k_wilson_low=round(wilson_low, 4),
        pass_hat_k_wilson_high=round(wilson_high, 4),
        cases=len(by_eval),
        incomplete_cases=incomplete,
        skipped_assertions=skipped,
        k=k,
    )


INFERENTIAL_MIN_CASES = 20


def _judge_overlap(grader_model: Optional[str], agent_models: Optional[dict]) -> Optional[bool]:
    if not grader_model or not agent_models:
        return None

    def bare(model: object) -> str:
        return str(model).rsplit("/", 1)[-1].lower()

    return any(model and bare(model) == bare(grader_model) for model in agent_models.values())


def _mean_or_none(values: list[float]) -> Optional[float]:
    return round(sum(values) / len(values), 4) if values else None


def _method_case_deltas(with_runs: list[dict], without_runs: list[dict]) -> dict[str, float]:
    """Per-case assertion-pass-rate delta split by grading method."""

    def rates(runs: list[dict]) -> dict[str, Optional[float]]:
        passed = {"llm": 0, "deterministic": 0, "unknown": 0}
        graded = {"llm": 0, "deterministic": 0, "unknown": 0}
        for run in runs:
            for assertion in (run.get("grading") or {}).get("assertion_results", []):
                if assertion.get("skipped"):
                    continue
                method_name = assertion.get("method")
                group = "llm" if method_name == "llm" else "unknown" if method_name == "unknown" else "deterministic"
                graded[group] += 1
                if assertion.get("passed"):
                    passed[group] += 1
        return {g: (passed[g] / graded[g] if graded[g] else None) for g in passed}

    with_rates = rates(with_runs)
    without_rates = rates(without_runs)
    return {
        group: with_rates[group] - without_rates[group]  # type: ignore[operator]
        for group in with_rates
        if with_rates[group] is not None and without_rates[group] is not None
    }


def _compute_paired_agent(agent_value: str, results: dict[str, dict]) -> PairedAgentStats:
    """Equal-case-weight paired with/without deltas for one agent (item 10).

    Pairing is by eval case (means over that case's runs per arm); runs are
    not matched by run_index because arms can complete different counts.
    Errored runs are excluded from the primary rates and counted as
    failures in the ``errors_as_fail`` sensitivity fields.
    """
    by_case: dict[str, dict] = {}
    for entry in results.values():
        if entry.get("agent") != agent_value or entry.get("eval_id") is None:
            continue
        case_id = str(entry["eval_id"])
        bucket = by_case.setdefault(
            case_id,
            {"with": [], "without": [], "errors_with": 0, "errors_without": 0, "should_trigger": True},
        )
        # False wins: a negative-control case must never be reclassified
        # positive by an entry that lacks the flag (e.g. early Harbor errors).
        bucket["should_trigger"] = bucket["should_trigger"] and bool(entry.get("should_trigger", True))
        arm = "with" if entry.get("with_skill") else "without"
        if "error" in entry:
            if not entry.get("skipped"):
                bucket[f"errors_{arm}"] += 1
            continue
        if "grading" in entry:
            bucket[arm].append(entry)

    cases: list[PairedCaseStats] = []
    wins = losses = ties = 0
    case_deltas: list[float] = []
    full_deltas: list[float] = []
    eaf_deltas: list[float] = []
    eaf_full_deltas: list[float] = []
    method_deltas: dict[str, list[float]] = {"deterministic": [], "llm": [], "unknown": []}
    trigger_deltas: dict[str, list[float]] = {"positive": [], "negative_control": []}
    trigger_full: dict[str, list[float]] = {"positive": [], "negative_control": []}
    negative_invoked: list[Optional[bool]] = []

    for case_id in sorted(by_case):
        bucket = by_case[case_id]
        with_runs = bucket["with"]
        without_runs = bucket["without"]

        def arm_rate(runs: list[dict]) -> Optional[float]:
            if not runs:
                return None
            return round(
                sum(float((r["grading"]["summary"] or {}).get("pass_rate") or 0.0) for r in runs) / len(runs), 4
            )

        def arm_full(runs: list[dict]) -> Optional[float]:
            if not runs:
                return None
            return round(sum(1 for r in runs if _is_full_pass(r)) / len(runs), 4)

        rate_with = arm_rate(with_runs)
        rate_without = arm_rate(without_runs)
        full_with = arm_full(with_runs)
        full_without = arm_full(without_runs)
        delta = round(rate_with - rate_without, 4) if rate_with is not None and rate_without is not None else None
        full_delta = round(full_with - full_without, 4) if full_with is not None and full_without is not None else None

        def eaf_rate(runs: list[dict], errors: int, full: bool) -> Optional[float]:
            denom = len(runs) + errors
            if denom == 0:
                return None
            numer = (
                sum(1 for r in runs if _is_full_pass(r))
                if full
                else sum(float((r["grading"]["summary"] or {}).get("pass_rate") or 0.0) for r in runs)
            )
            return numer / denom

        eaf_with = eaf_rate(with_runs, bucket["errors_with"], False)
        eaf_without = eaf_rate(without_runs, bucket["errors_without"], False)
        eaf_delta = round(eaf_with - eaf_without, 4) if eaf_with is not None and eaf_without is not None else None
        eaf_full_with = eaf_rate(with_runs, bucket["errors_with"], True)
        eaf_full_without = eaf_rate(without_runs, bucket["errors_without"], True)
        eaf_full_delta = (
            round(eaf_full_with - eaf_full_without, 4)
            if eaf_full_with is not None and eaf_full_without is not None
            else None
        )

        cases.append(
            PairedCaseStats(
                eval_id=case_id,
                agent=agent_value,
                should_trigger=bucket["should_trigger"],
                n_with=len(with_runs),
                n_without=len(without_runs),
                errors_with=bucket["errors_with"],
                errors_without=bucket["errors_without"],
                rate_with=rate_with,
                rate_without=rate_without,
                delta=delta,
                full_with=full_with,
                full_without=full_without,
                full_delta=full_delta,
            )
        )
        # Headline means are positive-case only (plan §1): negative-control
        # deltas are reported in by_trigger_class, never pooled into the
        # headline. Errors-as-fail uses the same case set as the primary.
        is_positive = bool(bucket["should_trigger"])
        if delta is not None:
            trigger = "positive" if is_positive else "negative_control"
            trigger_deltas[trigger].append(delta)
            if full_delta is not None:
                trigger_full[trigger].append(full_delta)
            if is_positive:
                case_deltas.append(delta)
                if delta > 1e-12:
                    wins += 1
                elif delta < -1e-12:
                    losses += 1
                else:
                    ties += 1
                if full_delta is not None:
                    full_deltas.append(full_delta)
                if eaf_delta is not None:
                    eaf_deltas.append(eaf_delta)
                if eaf_full_delta is not None:
                    eaf_full_deltas.append(eaf_full_delta)
                for group, method_delta in _method_case_deltas(with_runs, without_runs).items():
                    method_deltas[group].append(method_delta)
        if not bucket["should_trigger"]:
            negative_invoked.extend(r.get("skill_invoked") for r in with_runs)

    by_trigger = {
        name: {
            "cases": len(trigger_deltas[name]),
            "mean_case_delta": _mean_or_none(trigger_deltas[name]),
            "mean_full_pass_delta": _mean_or_none(trigger_full[name]),
        }
        for name in ("positive", "negative_control")
    }
    by_method = {
        group: {"cases": len(method_deltas[group]), "mean_case_delta": _mean_or_none(method_deltas[group])}
        for group in ("deterministic", "llm", "unknown")
    }

    # False-trigger lower bound (plan §1): invoked/total over ALL negative
    # with-skill runs — unknowns count in the denominator (assumed not
    # invoked), which is what makes it a lower bound.
    known_invoked = [v for v in negative_invoked if v is not None]
    false_trigger = round(sum(1 for v in known_invoked if v) / len(negative_invoked), 4) if negative_invoked else None
    unknown_share = round(1 - len(known_invoked) / len(negative_invoked), 4) if negative_invoked else None

    # Item 11: no inferential claims below INFERENTIAL_MIN_CASES cases.
    inferential_enabled = len(case_deltas) >= INFERENTIAL_MIN_CASES
    ci_low = ci_high = None
    inferential_method = None
    if inferential_enabled:
        boot = _bootstrap_delta(case_deltas)
        if boot is not None:
            ci_low, ci_high = boot["low"], boot["high"]
            # Case-resample bootstrap over the per-case deltas. Deviation
            # from plan item 11's Newcombe-at-k=1: Newcombe targets the
            # binary full-pass estimand, while this CI is for the
            # assertion-mean delta; one bootstrap covers both k regimes.
            inferential_method = "case_bootstrap"

    return PairedAgentStats(
        agent=agent_value,
        cases=cases,
        wins=wins,
        losses=losses,
        ties=ties,
        mean_case_delta=_mean_or_none(case_deltas),
        mean_full_pass_delta=_mean_or_none(full_deltas),
        errors_as_fail_mean_case_delta=_mean_or_none(eaf_deltas),
        errors_as_fail_mean_full_pass_delta=_mean_or_none(eaf_full_deltas),
        by_trigger_class=by_trigger,
        by_method=by_method,
        false_trigger_lower_bound=false_trigger,
        skill_invoked_unknown_share=unknown_share,
        inferential_enabled=inferential_enabled,
        inferential_min_cases=INFERENTIAL_MIN_CASES,
        inferential_method=inferential_method,
        mean_case_delta_ci_low=ci_low,
        mean_case_delta_ci_high=ci_high,
    )


def compute_benchmark(
    results: dict[str, dict],
    agents: list[AgentType],
    with_baseline: bool,
    *,
    grader_model: Optional[str] = None,
    backend: Optional[str] = None,
    agent_models: Optional[dict] = None,
) -> BenchmarkResult:
    """Compute the benchmark summary from a results dict.

    Module-level so it can be called from the ``grade`` command without a
    full ``EvalRunner`` instance. Computes a with/without-skill delta for
    EVERY agent (``deltas``); ``delta`` is kept for backward compatibility
    and is only set when exactly one agent was run. Also computes the
    Phase 1 paired per-case stats (``paired``) and records provenance.
    """
    run_summary = {}
    deltas: dict[str, DeltaStats] = {}

    for agent_type in agents:
        with_results = [
            r
            for k, r in results.items()
            if r.get("agent") == agent_type.value and r.get("with_skill") and "error" not in r
        ]
        without_results = [
            r
            for k, r in results.items()
            if r.get("agent") == agent_type.value and not r.get("with_skill") and "error" not in r
        ]

        with_stats = compute_stats(with_results)
        without_stats = compute_stats(without_results)

        run_summary[f"{agent_type.value}_with_skill"] = with_stats
        if with_baseline:
            run_summary[f"{agent_type.value}_without_skill"] = without_stats
            if with_results and without_results:
                cost_delta = None
                if with_stats.cost_usd is not None and without_stats.cost_usd is not None:
                    cost_delta = with_stats.cost_usd.mean - without_stats.cost_usd.mean
                deltas[agent_type.value] = DeltaStats(
                    pass_rate=with_stats.pass_rate.mean - without_stats.pass_rate.mean,
                    time_seconds=with_stats.time_seconds.mean - without_stats.time_seconds.mean,
                    tokens=with_stats.tokens.mean - without_stats.tokens.mean,
                    cost_usd=cost_delta,
                )

    delta = None
    if len(agents) == 1 and agents[0].value in deltas:
        delta = deltas[agents[0].value]

    paired: dict[str, PairedAgentStats] = {}
    if with_baseline:
        for agent_type in agents:
            paired[agent_type.value] = _compute_paired_agent(agent_type.value, results)

    return BenchmarkResult(
        run_summary=run_summary,
        deltas=deltas,
        delta=delta,
        paired=paired,
        backend=backend,
        grader_model=grader_model,
        judge_overlap=_judge_overlap(grader_model, agent_models),
    )
