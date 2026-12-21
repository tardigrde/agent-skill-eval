"""Execution CLI commands: run, export-harbor, run-all, rerun-failed."""

from __future__ import annotations

import json
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

import typer
from rich.table import Table

from agent_skill_eval.atomic import write_json_atomic
from agent_skill_eval.backends import RunRequest, get_backend
from agent_skill_eval.cli.app import app, console
from agent_skill_eval.cli.common import (
    AGENT_CHOICES,
    _agent_model_manifest,
    _apply_analysis_options,
    _build_budget_config,
    _changed_paths_since,
    _cleanup_iteration,
    _failed_rerun_commands,
    _filter_pairs_by_changes,
    _grader_candidate_overlap,
    _grader_settings,
    _load_pricing_config,
    _missing_grader_credentials_message,
    _parse_agent_models,
    _parse_agent_type_options,
    _print_validation_report,
    _resolve_cli_profile,
    _validate_codex_sandbox,
)
from agent_skill_eval.config import resolve_profile_opencode_endpoint
from agent_skill_eval.discovery import _discover_eval_suites, _discover_skills, _skill_eval_pairs
from agent_skill_eval.graders import LLMGrader
from agent_skill_eval.harbor.export import export_suite
from agent_skill_eval.hooks import HookError
from agent_skill_eval.infra.subprocess import DEFAULT_HARBOR_JOB_TIMEOUT, run_cmd
from agent_skill_eval.models import SIDE_EFFECT_LEVELS, AgentType
from agent_skill_eval.reports import (
    _load_run_all_manifest_file,
    _write_run_all_junit,
)
from agent_skill_eval.skills import SkillInstaller
from agent_skill_eval.summary import build_summary_from_artifacts, load_summary
from agent_skill_eval.trigger_eval import run_trigger_eval
from agent_skill_eval.validation import EvalSuiteValidationError, load_and_validate_suite


@app.command()
def run(
    skill: Path = typer.Option(..., "--skill", "-s", help="Path to skill directory containing SKILL.md"),
    evals: Path = typer.Option(..., "--evals", "-e", help="Path to evals.json file"),
    backend: str = typer.Option(
        "native",
        "--backend",
        help="Execution backend: native (host, not isolated) or harbor (Docker, isolated)",
    ),
    agents: list[str] = typer.Option(
        ["opencode"],
        "--agent",
        "-a",
        help=f"Agent(s) to evaluate: {AGENT_CHOICES}",
    ),
    harbor_base_image: str = typer.Option(
        "python:3.12-slim",
        "--harbor-base-image",
        help="Base image for exported Harbor tasks (must provide git and a POSIX shell)",
    ),
    harbor_workdir: str = typer.Option("/app", "--harbor-workdir", help="Working directory in Harbor tasks"),
    harbor_task_version: str = typer.Option("1.0", "--harbor-task-version", help="Version written to task.toml"),
    harbor_jobs_dir: Optional[Path] = typer.Option(None, "--harbor-jobs-dir", help="Directory for Harbor job results"),
    harbor_api_key_name: Optional[str] = typer.Option(
        None,
        "--harbor-api-key-name",
        help="Name of the host environment variable that holds the agent's inference API key (Harbor backend)",
    ),
    harbor_bin: Optional[str] = typer.Option(
        None, "--harbor-bin", help="Harbor CLI executable (default: find 'harbor' on PATH)"
    ),
    grader_concurrency: int = typer.Option(
        4,
        "--grader-concurrency",
        help="Max concurrent LLM grading threads during Harbor import",
    ),
    write_baseline: Optional[Path] = typer.Option(
        None, "--write-baseline", help="Write a baseline JSON for a later --compare"
    ),
    compare_baseline: Optional[Path] = typer.Option(None, "--compare", help="Compare this run to a baseline JSON"),
    workspace: Path = typer.Option(
        Path.cwd() / "eval-workspace",
        "--workspace",
        "-w",
        help="Base directory for eval workspace",
    ),
    iteration: int = typer.Option(1, "--iteration", "-i", help="Iteration number"),
    concurrency: int = typer.Option(1, "--concurrency", "-c", help="Number of parallel eval runs"),
    baseline: bool = typer.Option(True, "--baseline/--no-baseline", help="Run without-skill baseline"),
    grader_model: Optional[str] = typer.Option(None, "--grader-model", help="LLM model for rubric grading"),
    grader_base_url: Optional[str] = typer.Option(None, "--grader-base-url", help="Custom API base URL for grader"),
    grader_api: Optional[str] = typer.Option(
        None,
        "--grader-api",
        help="Grader API shape: chat-completions or responses (auto-detected; see README)",
    ),
    grader_key_file: Optional[Path] = typer.Option(
        None,
        "--grader-key-file",
        help="Read the LLM grader API key from this file instead of environment variables",
    ),
    profile: Optional[str] = typer.Option(
        None,
        "--profile",
        "-P",
        help="Named profile from ase.toml / ~/.config/agent-skill-eval/config.toml, or built-in 'opencode'",
    ),
    codex_sandbox: Optional[str] = typer.Option(
        None,
        "--codex-sandbox",
        help="Codex sandbox policy: read-only, workspace-write (default), or danger-full-access",
    ),
    allow_insecure_base_url: bool = typer.Option(
        False,
        "--allow-insecure-base-url",
        help="Allow http (non-loopback) grader/harness base URLs that carry credentials",
    ),
    allow_host_exec: bool = typer.Option(
        False,
        "--allow-host-exec",
        help="Allow command_passes assertions to execute commands directly on the host (native backend)",
    ),
    allow_external_skill_links: bool = typer.Option(
        False,
        "--allow-external-skill-links",
        help="Allow skill files that are symlinks to locations outside the skill directory",
    ),
    no_regrade_snapshot: bool = typer.Option(
        False,
        "--no-regrade-snapshot",
        help="Do not capture the per-run regrade snapshot (listing + graded files)",
    ),
    keep_workspace: bool = typer.Option(
        False,
        "--keep-workspace",
        help="Keep agent workspaces after the run (same as ASE_KEEP_WORKSPACE=1)",
    ),
    resume: bool = typer.Option(
        False,
        "--resume",
        help="Resume this iteration: skip runs with a matching completion marker "
        "(static/local-only only; needs explicit --agent-model)",
    ),
    force: bool = typer.Option(
        False,
        "--force",
        help="Overwrite an existing completed iteration instead of refusing",
    ),
    source_repo: Optional[str] = typer.Option(
        None, "--source-repo", help="Git repo URL to clone as workspace (instead of fresh git init)"
    ),
    auto_cleanup: bool = typer.Option(
        False,
        "--cleanup",
        help="Auto-cleanup PRs/MRs, branches, and workspaces after run",
    ),
    agent_models: list[str] = typer.Option(
        [],
        "--agent-model",
        "-m",
        help="Model for an agent as 'agent=model' (e.g. 'claude-code=haiku', 'codex=gpt-5-mini'). "
        "A bare 'model' value applies to all selected agents. Repeatable.",
    ),
    harness_base_url: Optional[str] = typer.Option(
        None,
        "--harness-base-url",
        help="API base URL injected into each agent CLI's environment "
        "(ANTHROPIC_BASE_URL for claude-code, OPENAI_BASE_URL for codex/opencode)",
    ),
    runs: int = typer.Option(1, "--runs", "-n", help="Number of runs per (eval, agent, config) for pass@k stats"),
    reasoning_effort: Optional[str] = typer.Option(
        None,
        "--reasoning-effort",
        help="Reasoning effort passed to agents that support it (codex: "
        "model_reasoning_effort, e.g. minimal/low/medium/high/xhigh). Without it, "
        "agents inherit their own local config. Recorded in run_meta.json.",
    ),
    agent_timeout: Optional[int] = typer.Option(
        None, "--timeout", help="Per-run agent timeout in seconds (default 600, env ASE_AGENT_TIMEOUT)"
    ),
    agent_retries: Optional[int] = typer.Option(
        None, "--retries", help="Retries on agent timeout/non-zero exit (default 1, env ASE_AGENT_RETRIES)"
    ),
    eval_ids: list[str] = typer.Option(
        [],
        "--eval-id",
        help="Only run the eval case with this id. Repeatable for multiple cases.",
    ),
    side_effect_levels: list[str] = typer.Option(
        [],
        "--side-effect-level",
        help=f"Only run eval cases with this side-effect level. Repeatable. Choices: {', '.join(SIDE_EFFECT_LEVELS)}",
    ),
    max_input_tokens_per_case: Optional[int] = typer.Option(
        None, "--max-input-tokens-per-case", help="Budget: max input tokens per run (checked after the run)"
    ),
    max_non_cached_input_tokens_per_case: Optional[int] = typer.Option(
        None,
        "--max-non-cached-input-tokens-per-case",
        help="Budget: max non-cached (billable-rate) input tokens per run (checked after the run)",
    ),
    max_output_tokens_per_case: Optional[int] = typer.Option(
        None, "--max-output-tokens-per-case", help="Budget: max output tokens per run (checked after the run)"
    ),
    max_reasoning_tokens_per_case: Optional[int] = typer.Option(
        None,
        "--max-reasoning-tokens-per-case",
        help="Budget: max reasoning output tokens per run; only enforced for "
        "agents that report reasoning telemetry (checked after the run)",
    ),
    max_total_tokens_per_case: Optional[int] = typer.Option(
        None, "--max-total-tokens-per-case", help="Budget: max total tokens per run (checked after the run)"
    ),
    max_cost_per_case: Optional[float] = typer.Option(
        None, "--max-cost-per-case", help="Budget: max USD cost per run (needs a cost source; checked after the run)"
    ),
    max_duration_per_case: Optional[float] = typer.Option(
        None,
        "--max-duration-per-case",
        help="Budget: max seconds per run including retries (post-run check; --timeout still kills mid-run)",
    ),
    budget_action: str = typer.Option(
        "fail",
        "--budget-action",
        help="What a budget violation does: warn (print only), fail (failed 'budget' "
        "assertion in grading), stop-suite (fail + skip runs not yet started)",
    ),
    pre_run_commands: list[str] = typer.Option(
        [],
        "--pre-run-command",
        help="Shell command run once before any agent case (setup/preflight). "
        "Non-zero exit aborts the suite before any model call. Repeatable. "
        "Receives ASE_* run metadata env vars.",
    ),
    post_grade_commands: list[str] = typer.Option(
        [],
        "--post-grade-command",
        help="Shell command run per case after grading (external side-effect grader). "
        "stdout JSON [{text, passed, evidence}] is merged into grading.json; "
        "non-zero exit adds a failed check. Repeatable. Receives ASE_* env vars.",
    ),
    post_run_commands: list[str] = typer.Option(
        [],
        "--post-run-command",
        help="Shell command run once after the suite (teardown). Failures are "
        "recorded in summary.json but don't fail the run. Repeatable.",
    ),
    pricing_config: Optional[Path] = typer.Option(
        None,
        "--pricing-config",
        help="JSON file mapping model id -> {prompt, completion, input_cache_read, "
        "input_cache_write} USD-per-token rates, used to compute cost_usd for "
        "agents whose CLI reports no cost (e.g. codex)",
    ),
):
    """Run skill evaluations."""
    if not skill.exists():
        console.print(f"[red]Skill path not found: {skill}[/red]")
        raise typer.Exit(1)
    if not evals.exists():
        console.print(f"[red]Evals file not found: {evals}[/red]")
        raise typer.Exit(1)

    agent_types = _parse_agent_type_options(agents)

    agent_model_map = _parse_agent_models(agent_models, agent_types)

    try:
        installer = SkillInstaller(skill, allow_external_skill_links=allow_external_skill_links)
        for problem in installer.frontmatter_problems():
            console.print(f"[yellow]Warning: {problem}[/yellow]")
        for warning in installer.frontmatter_warnings():
            console.print(f"[yellow]Warning: {warning}[/yellow]")
    except FileNotFoundError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(1)

    resolved_profile = _resolve_cli_profile(profile)
    grader = _grader_settings(
        grader_model=grader_model,
        grader_base_url=grader_base_url,
        grader_key_file=grader_key_file,
        grader_api=grader_api,
        allow_insecure_base_url=allow_insecure_base_url,
        profile=resolved_profile,
    )
    if resolved_profile is not None:
        for agent_name, model_name in resolved_profile.agent_models.items():
            try:
                agent_enum = AgentType(agent_name)
            except ValueError:
                continue
            if agent_enum in agent_types and agent_enum not in agent_model_map and model_name:
                agent_model_map[agent_enum] = model_name
        ep = grader.get("opencode_endpoint")
        if ep is not None and AgentType.OPENCODE in agent_types and AgentType.OPENCODE not in agent_model_map:
            agent_model_map[AgentType.OPENCODE] = ep.full_model
        if harness_base_url is None and resolved_profile.harness_base_url:
            harness_base_url = resolved_profile.harness_base_url
        if reasoning_effort is None and resolved_profile.reasoning_effort:
            reasoning_effort = resolved_profile.reasoning_effort
        if agent_timeout is None and resolved_profile.agent_timeout is not None:
            agent_timeout = resolved_profile.agent_timeout
        if agent_retries is None and resolved_profile.agent_retries is not None:
            agent_retries = resolved_profile.agent_retries

    if grader["model"] and not LLMGrader.has_credentials(
        grader["key_file"],
        grader["api"],
        grader["base_url"],
        api_key=grader["api_key"],
        api_key_env=grader["api_key_env"],
    ):
        missing = _missing_grader_credentials_message(
            grader["key_file"], grader["api"], grader["base_url"], grader["api_key_env"]
        )
        console.print(
            f"[yellow]Warning: {missing}. Assertions that need LLM rubric grading "
            "will be SKIPPED (not failed).[/yellow]"
        )

    codex_sandbox = _validate_codex_sandbox(codex_sandbox)
    _overlap = _grader_candidate_overlap(grader["model"], agent_model_map)
    if _overlap:
        console.print(f"[yellow]Warning: {_overlap}[/yellow]")

    budget = _build_budget_config(
        max_input_tokens=max_input_tokens_per_case,
        max_non_cached_input_tokens=max_non_cached_input_tokens_per_case,
        max_output_tokens=max_output_tokens_per_case,
        max_total_tokens=max_total_tokens_per_case,
        max_reasoning_tokens=max_reasoning_tokens_per_case,
        max_cost_usd=max_cost_per_case,
        max_duration_seconds=max_duration_per_case,
        action=budget_action,
    )

    pricing = _load_pricing_config(pricing_config)

    if backend not in {"native", "harbor"}:
        console.print(f"[red]Unknown backend: {backend}. Use native or harbor.[/red]")
        raise typer.Exit(2)

    backend_impl = get_backend(backend)
    request = RunRequest(
        skill_path=skill,
        evals_path=evals,
        workspace_base=workspace,
        iteration=iteration,
        agents=agent_types,
        agent_models=dict(agent_model_map),
        concurrency=concurrency,
        with_baseline=baseline,
        runs=runs,
        eval_ids=eval_ids,
        side_effect_levels=side_effect_levels,
        grader_model=grader["model"],
        grader_base_url=grader["base_url"],
        grader_api=grader["api"],
        grader_key_file=grader["key_file"],
        grader_api_key=grader["api_key"],
        grader_api_key_env=grader["api_key_env"],
        grader_allowed_models=grader["allowed_models"],
        source_repo=source_repo,
        harness_base_url=harness_base_url,
        agent_timeout=agent_timeout,
        agent_max_retries=agent_retries,
        budget=budget,
        pricing=pricing,
        pre_run_commands=pre_run_commands,
        post_grade_commands=post_grade_commands,
        post_run_commands=post_run_commands,
        reasoning_effort=reasoning_effort,
        codex_sandbox=codex_sandbox,
        allow_external_skill_links=allow_external_skill_links,
        allow_insecure_base_url=grader["allow_insecure_base_url"],
        allow_host_exec=allow_host_exec,
        regrade_snapshot=not no_regrade_snapshot,
        keep_workspace=keep_workspace,
        resume=resume,
        force=force,
        base_image=harbor_base_image,
        workdir=harbor_workdir,
        task_version=harbor_task_version,
        harbor_bin=harbor_bin,
        jobs_dir=harbor_jobs_dir,
        agent_api_key_name=harbor_api_key_name,
        grader_concurrency=max(1, grader_concurrency),
    )

    if backend == "harbor" and (no_regrade_snapshot or keep_workspace):
        console.print(
            "[yellow]Warning: --no-regrade-snapshot/--keep-workspace are "
            "native-backend options and are ignored on Harbor.[/yellow]"
        )

    capability_errors = backend_impl.validate_request(request)
    if capability_errors:
        for err in capability_errors:
            console.print(f"[red]{err}[/red]")
        raise typer.Exit(1)

    if backend == "native":
        try:
            _, validation_report = load_and_validate_suite(
                evals,
                eval_ids=eval_ids or None,
                side_effect_levels=side_effect_levels or None,
            )
        except (ValueError, EvalSuiteValidationError) as e:
            console.print(f"[red]{e}[/red]")
            raise typer.Exit(1)
        _print_validation_report(validation_report)

    try:
        result_dir = backend_impl.run(request).iteration_dir
    except HookError as e:
        console.print(f"[red]{e}[/red]")
        console.print("[red]Suite aborted by pre-run hook; no agent was run.[/red]")
        raise typer.Exit(1)
    except (ValueError, EvalSuiteValidationError, RuntimeError, subprocess.CalledProcessError) as e:
        prefix = "Harbor run failed: " if backend == "harbor" else ""
        console.print(f"[red]{prefix}{e}[/red]")
        raise typer.Exit(1)

    console.print(f"\n[bold green]Done! Results in: {result_dir}[/bold green]")
    _apply_analysis_options(result_dir, write_baseline, compare_baseline)

    if auto_cleanup:
        console.print()
        console.print("[yellow]Running cleanup...[/yellow]")
        _cleanup_iteration(result_dir, workspace)
        console.print("[green]Cleanup complete![/green]")


@app.command(name="export-harbor")
def export_harbor(
    evals: Path = typer.Option(..., "--evals", "-e", help="Path to evals.json file"),
    skill: Path = typer.Option(..., "--skill", "-s", help="Path to skill directory containing SKILL.md"),
    out: Path = typer.Option(..., "--out", "-o", help="Directory for the exported Harbor tasks"),
    base_image: str = typer.Option(
        "python:3.12-slim",
        "--base-image",
        help="Base image for the agent environment (must provide a POSIX shell and git)",
    ),
    workdir: str = typer.Option("/app", "--workdir", help="Working directory inside the task container"),
    task_version: str = typer.Option("1.0", "--task-version", help="Semantic version written to each task.toml"),
    eval_ids: list[str] = typer.Option([], "--eval-id", help="Only export this eval id. Repeatable."),
    side_effect_levels: list[str] = typer.Option(
        [],
        "--side-effect-level",
        help="Only export eval cases with this side-effect level. Repeatable. "
        f"Choices: {', '.join(SIDE_EFFECT_LEVELS)}",
    ),
    force: bool = typer.Option(False, "--force", help="Replace a non-empty output directory"),
    allow_external_skill_links: bool = typer.Option(
        False,
        "--allow-external-skill-links",
        help="Allow skill files that are symlinks to locations outside the skill directory",
    ),
) -> None:
    """Export an eval suite as a directory of Harbor tasks."""

    try:
        manifest = export_suite(
            evals_path=evals,
            skill_path=skill,
            out_dir=out,
            base_image=base_image,
            workdir=workdir,
            task_version=task_version,
            eval_ids=eval_ids,
            side_effect_levels=side_effect_levels,
            force=force,
            allow_external_skill_links=allow_external_skill_links,
        )
    except (ValueError, FileNotFoundError) as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(1)

    task_count = len(manifest.tasks)
    console.print(f"[green]Exported {len(manifest.cases)} case(s) as {task_count} Harbor task(s) to {out}[/green]")
    console.print(f"Skill: [bold]{manifest.skill_name}[/bold] (hash {manifest.skill_hash[:12]})")
    console.print(
        f"Next: run [bold]harbor lint[/bold] on each task under {out / 'tasks'}, then start the two arm jobs."
    )


@app.command(name="run-all")
def run_all(
    root: Path = typer.Option(Path.cwd(), "--root", "-r", help="Directory to recursively search for paired suites"),
    agents: list[str] = typer.Option(
        ["opencode"],
        "--agent",
        "-a",
        help=f"Agent(s) to evaluate: {AGENT_CHOICES}",
    ),
    workspace: Path = typer.Option(
        Path.cwd() / "eval-workspace",
        "--workspace",
        "-w",
        help="Base directory for eval workspaces and aggregate manifest",
    ),
    iteration: int = typer.Option(1, "--iteration", "-i", help="Iteration number"),
    concurrency: int = typer.Option(1, "--concurrency", "-c", help="Number of parallel eval runs within each suite"),
    grader_concurrency: int = typer.Option(
        4,
        "--grader-concurrency",
        help="Max concurrent LLM grading threads per suite (Harbor backend)",
    ),
    suite_concurrency: int = typer.Option(
        1,
        "--suite-concurrency",
        help="Number of discovered skill suites to run concurrently",
    ),
    backend: str = typer.Option(
        "native",
        "--backend",
        help="Execution backend for each suite: native (host workspaces) or harbor (Docker containers)",
    ),
    base_image: str = typer.Option(
        "python:3.12-slim",
        "--base-image",
        help="Base Docker image for Harbor task environments (Harbor backend)",
    ),
    workdir: str = typer.Option(
        "/app",
        "--workdir",
        help="Workspace directory inside the Harbor container (Harbor backend)",
    ),
    harbor_bin: Optional[str] = typer.Option(
        None,
        "--harbor-bin",
        help="Path to the harbor CLI executable (Harbor backend)",
    ),
    jobs_dir: Optional[Path] = typer.Option(
        None,
        "--jobs-dir",
        help="Directory for Harbor job outputs (Harbor backend)",
    ),
    baseline: bool = typer.Option(True, "--baseline/--no-baseline", help="Run without-skill baseline"),
    grader_model: Optional[str] = typer.Option(None, "--grader-model", help="LLM model for rubric grading"),
    grader_base_url: Optional[str] = typer.Option(None, "--grader-base-url", help="Custom API base URL for grader"),
    grader_api: Optional[str] = typer.Option(
        None,
        "--grader-api",
        help="Grader API shape: chat-completions or responses (auto-detected; see README)",
    ),
    grader_key_file: Optional[Path] = typer.Option(
        None,
        "--grader-key-file",
        help="Read the LLM grader API key from this file instead of environment variables",
    ),
    profile: Optional[str] = typer.Option(
        None,
        "--profile",
        "-P",
        help="Named profile from ase.toml / ~/.config/agent-skill-eval/config.toml, or built-in 'opencode'",
    ),
    codex_sandbox: Optional[str] = typer.Option(
        None,
        "--codex-sandbox",
        help="Codex sandbox policy: read-only, workspace-write (default), or danger-full-access",
    ),
    allow_insecure_base_url: bool = typer.Option(
        False,
        "--allow-insecure-base-url",
        help="Allow http (non-loopback) grader/harness base URLs that carry credentials",
    ),
    allow_host_exec: bool = typer.Option(
        False,
        "--allow-host-exec",
        help="Allow command_passes assertions to execute commands directly on the host (native backend)",
    ),
    allow_external_skill_links: bool = typer.Option(
        False,
        "--allow-external-skill-links",
        help="Allow skill files that are symlinks to locations outside the skill directory",
    ),
    no_regrade_snapshot: bool = typer.Option(
        False,
        "--no-regrade-snapshot",
        help="Do not capture per-run regrade snapshots (native backend)",
    ),
    keep_workspace: bool = typer.Option(
        False,
        "--keep-workspace",
        help="Keep agent workspaces after runs (same as ASE_KEEP_WORKSPACE=1)",
    ),
    resume: bool = typer.Option(
        False,
        "--resume",
        help="Resume each suite iteration: skip marker-complete runs "
        "(static/local-only only; needs explicit --agent-model)",
    ),
    force: bool = typer.Option(
        False,
        "--force",
        help="Overwrite existing completed iterations instead of failing those suites",
    ),
    source_repo: Optional[str] = typer.Option(
        None, "--source-repo", help="Git repo URL to clone as workspace for each suite"
    ),
    agent_models: list[str] = typer.Option(
        [],
        "--agent-model",
        "-m",
        help="Model for an agent as 'agent=model'. A bare value applies to all selected agents. Repeatable.",
    ),
    harness_base_url: Optional[str] = typer.Option(None, "--harness-base-url", help="Agent CLI API base URL"),
    runs: int = typer.Option(1, "--runs", "-n", help="Number of runs per (eval, agent, config)"),
    side_effect_levels: list[str] = typer.Option(
        [],
        "--side-effect-level",
        help=f"Only run eval cases with this side-effect level. Repeatable. Choices: {', '.join(SIDE_EFFECT_LEVELS)}",
    ),
    agent_timeout: Optional[int] = typer.Option(None, "--timeout", help="Per-run agent timeout in seconds"),
    agent_retries: Optional[int] = typer.Option(None, "--retries", help="Retries on agent timeout/non-zero exit"),
    reasoning_effort: Optional[str] = typer.Option(None, "--reasoning-effort", help="Reasoning effort for Codex"),
    max_input_tokens_per_case: Optional[int] = typer.Option(
        None, "--max-input-tokens-per-case", help="Budget: max input tokens per run (checked after the run)"
    ),
    max_non_cached_input_tokens_per_case: Optional[int] = typer.Option(
        None,
        "--max-non-cached-input-tokens-per-case",
        help="Budget: max non-cached input tokens per run (checked after the run)",
    ),
    max_output_tokens_per_case: Optional[int] = typer.Option(
        None, "--max-output-tokens-per-case", help="Budget: max output tokens per run (checked after the run)"
    ),
    max_reasoning_tokens_per_case: Optional[int] = typer.Option(
        None,
        "--max-reasoning-tokens-per-case",
        help="Budget: max reasoning output tokens per run when telemetry is available",
    ),
    max_total_tokens_per_case: Optional[int] = typer.Option(
        None, "--max-total-tokens-per-case", help="Budget: max total tokens per run (checked after the run)"
    ),
    max_cost_per_case: Optional[float] = typer.Option(
        None, "--max-cost-per-case", help="Budget: max USD cost per run (needs a cost source)"
    ),
    max_duration_per_case: Optional[float] = typer.Option(
        None, "--max-duration-per-case", help="Budget: max seconds per run including retries"
    ),
    budget_action: str = typer.Option(
        "fail",
        "--budget-action",
        help="What a budget violation does: warn, fail, or stop-suite",
    ),
    pre_run_commands: list[str] = typer.Option(
        [],
        "--pre-run-command",
        help="Shell command run once before each discovered suite. Repeatable.",
    ),
    post_grade_commands: list[str] = typer.Option(
        [],
        "--post-grade-command",
        help="Shell command run per case after grading for each discovered suite. Repeatable.",
    ),
    post_run_commands: list[str] = typer.Option(
        [],
        "--post-run-command",
        help="Shell command run once after each discovered suite. Repeatable.",
    ),
    pricing_config: Optional[Path] = typer.Option(
        None,
        "--pricing-config",
        help="JSON file mapping model id to USD-per-token rates for cost budgets",
    ),
    fail_on_assertions: bool = typer.Option(
        False,
        "--fail-on-assertions/--no-fail-on-assertions",
        help="Exit non-zero when any completed run has failed assertions",
    ),
    min_pass_rate: Optional[float] = typer.Option(
        None,
        "--min-pass-rate",
        help="Exit non-zero when any suite config pass rate is below this threshold (0.0 to 1.0)",
    ),
    junit_xml: Optional[Path] = typer.Option(
        None,
        "--junit-xml",
        help="Write a JUnit XML report for the aggregate run-all result",
    ),
    plan_only: bool = typer.Option(
        False,
        "--plan-only",
        help="Validate and write the run-all manifest without running any agent suites",
    ),
    changed_only: bool = typer.Option(
        False,
        "--changed-only/--all-suites",
        help="Only run paired suites whose skill or eval files changed since --base-ref",
    ),
    base_ref: str = typer.Option("origin/main", "--base-ref", help="Git ref to diff against for --changed-only"),
):
    """Run every paired skill/eval suite discovered under a repo."""
    started = time.time()
    if min_pass_rate is not None and not 0 <= min_pass_rate <= 1:
        console.print("[red]--min-pass-rate must be between 0.0 and 1.0[/red]")
        raise typer.Exit(1)
    if suite_concurrency < 1:
        console.print("[red]--suite-concurrency must be at least 1[/red]")
        raise typer.Exit(1)
    try:
        backend_impl = get_backend(backend)
    except ValueError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(1)
    agent_types = _parse_agent_type_options(agents)
    agent_model_map = _parse_agent_models(agent_models, agent_types)
    resolved_profile = _resolve_cli_profile(profile)
    grader = _grader_settings(
        grader_model=grader_model,
        grader_base_url=grader_base_url,
        grader_key_file=grader_key_file,
        grader_api=grader_api,
        allow_insecure_base_url=allow_insecure_base_url,
        profile=resolved_profile,
    )
    if resolved_profile is not None:
        for agent_name, model_name in resolved_profile.agent_models.items():
            try:
                agent_enum = AgentType(agent_name)
            except ValueError:
                continue
            if agent_enum in agent_types and agent_enum not in agent_model_map and model_name:
                agent_model_map[agent_enum] = model_name
        ep = grader.get("opencode_endpoint")
        if ep is not None and AgentType.OPENCODE in agent_types and AgentType.OPENCODE not in agent_model_map:
            agent_model_map[AgentType.OPENCODE] = ep.full_model
        if harness_base_url is None and resolved_profile.harness_base_url:
            harness_base_url = resolved_profile.harness_base_url
        if reasoning_effort is None and resolved_profile.reasoning_effort:
            reasoning_effort = resolved_profile.reasoning_effort
        if agent_timeout is None and resolved_profile.agent_timeout is not None:
            agent_timeout = resolved_profile.agent_timeout
        if agent_retries is None and resolved_profile.agent_retries is not None:
            agent_retries = resolved_profile.agent_retries
    budget = _build_budget_config(
        max_input_tokens=max_input_tokens_per_case,
        max_non_cached_input_tokens=max_non_cached_input_tokens_per_case,
        max_output_tokens=max_output_tokens_per_case,
        max_total_tokens=max_total_tokens_per_case,
        max_reasoning_tokens=max_reasoning_tokens_per_case,
        max_cost_usd=max_cost_per_case,
        max_duration_seconds=max_duration_per_case,
        action=budget_action,
    )
    pricing = _load_pricing_config(pricing_config)
    if grader["model"] and not LLMGrader.has_credentials(
        grader["key_file"],
        grader["api"],
        grader["base_url"],
        api_key=grader["api_key"],
        api_key_env=grader["api_key_env"],
    ):
        missing = _missing_grader_credentials_message(
            grader["key_file"], grader["api"], grader["base_url"], grader["api_key_env"]
        )
        console.print(
            f"[yellow]Warning: {missing}. Assertions that need LLM rubric grading "
            "will be SKIPPED (not failed).[/yellow]"
        )

    codex_sandbox = _validate_codex_sandbox(codex_sandbox)
    _overlap = _grader_candidate_overlap(grader["model"], agent_model_map)
    if _overlap:
        console.print(f"[yellow]Warning: {_overlap}[/yellow]")

    if not plan_only:
        probe_req = RunRequest(
            skill_path=root,
            evals_path=root / "evals.json",
            workspace_base=workspace,
            iteration=iteration,
            agents=list(agent_types),
            agent_models=dict(agent_model_map),
            concurrency=concurrency,
            with_baseline=baseline,
            runs=runs,
            codex_sandbox=codex_sandbox,
            resume=resume,
            force=force,
            base_image=base_image,
            workdir=workdir,
            harbor_bin=harbor_bin,
            jobs_dir=jobs_dir,
            grader_concurrency=max(1, grader_concurrency),
        )
        cap_errors = backend_impl.validate_request(probe_req)
        if cap_errors:
            for err in cap_errors:
                console.print(f"[red]{err}[/red]")
            raise typer.Exit(1)

    suites = _discover_eval_suites(root)
    skills = _discover_skills(root)
    all_pairs = _skill_eval_pairs(root, suites, skills)
    # Ambiguous/problem pairings are errors listing candidates — never
    # silently dropped from the run.
    problem_pairs = [pair for pair in all_pairs if pair["status"] == "problem"]
    if problem_pairs:
        for pair in problem_pairs:
            console.print(
                f"[red]Pairing problem for {pair.get('skill')}: {'; '.join(pair.get('problems') or [])}[/red]"
            )
        raise typer.Exit(1)
    pairs = [pair for pair in all_pairs if pair["status"] == "paired" and pair["evals_path"]]
    changed_paths: list[str] = []
    if changed_only:
        try:
            changed_paths = _changed_paths_since(root, base_ref)
        except EvalSuiteValidationError as e:
            console.print(f"[red]{e}[/red]")
            raise typer.Exit(1)
        pairs = _filter_pairs_by_changes(pairs, changed_paths)

    if not pairs:
        if changed_only:
            workspace.mkdir(parents=True, exist_ok=True)
            aggregate = {
                "schema_version": 1,
                "backend": backend,
                "root": str(root),
                "iteration": iteration,
                "side_effect_levels": side_effect_levels,
                "suite_concurrency": suite_concurrency,
                "agents": [agent.value for agent in agent_types],
                "agent_models": _agent_model_manifest(agent_model_map),
                "harness_base_url": harness_base_url,
                "reasoning_effort": reasoning_effort,
                "timeout": agent_timeout,
                "retries": agent_retries,
                "runs": runs,
                "baseline": baseline,
                "grader_model": grader["model"],
                "grader_base_url": grader["base_url"],
                "grader_api": grader["api"],
                "grader_key_file": str(grader["key_file"]) if grader["key_file"] else None,
                "profile": grader["profile"],
                "plan_only": plan_only,
                "changed_only": True,
                "base_ref": base_ref,
                "changed_paths": changed_paths,
                "source_repo": source_repo,
                "budget": budget.model_dump() if budget.enabled else None,
                "pricing_config": str(pricing_config) if pricing_config else None,
                "hook_counts": {
                    "pre_run": len(pre_run_commands),
                    "post_grade": len(post_grade_commands),
                    "post_run": len(post_run_commands),
                },
                "suites": [],
                "failures": 0,
                "skipped": 0,
                "runs_failed_grading": 0,
                "suites_failed_grading": 0,
                "suites_below_min_pass_rate": 0,
                "min_pass_rate": min_pass_rate,
                "duration_seconds": round(time.time() - started, 1),
                "clean": True,
            }
            manifest_path = workspace / f"run-all-iteration-{iteration}.json"
            write_json_atomic(manifest_path, aggregate)
            console.print(f"[yellow]No paired skill/eval suites changed since {base_ref}[/yellow]")
            console.print(f"[green]Wrote aggregate manifest: {manifest_path}[/green]")
            if junit_xml:
                junit_path = _write_run_all_junit(aggregate, junit_xml)
                console.print(f"[green]Wrote JUnit XML report: {junit_path}[/green]")
            return
        console.print(f"[red]No paired skill/eval suites found under {root}[/red]")
        raise typer.Exit(1)

    workspace.mkdir(parents=True, exist_ok=True)
    aggregate = {
        "schema_version": 1,
        "backend": backend,
        "harbor_base_image": base_image if backend == "harbor" else None,
        "harbor_workdir": workdir if backend == "harbor" else None,
        "harbor_bin": harbor_bin if backend == "harbor" else None,
        "harbor_jobs_dir": str(jobs_dir) if (backend == "harbor" and jobs_dir) else None,
        "root": str(root),
        "iteration": iteration,
        "side_effect_levels": side_effect_levels,
        "suite_concurrency": suite_concurrency,
        "agents": [agent.value for agent in agent_types],
        "agent_models": _agent_model_manifest(agent_model_map),
        "harness_base_url": harness_base_url,
        "reasoning_effort": reasoning_effort,
        "timeout": agent_timeout,
        "retries": agent_retries,
        "runs": runs,
        "baseline": baseline,
        "grader_model": grader["model"],
        "grader_base_url": grader["base_url"],
        "grader_api": grader["api"],
        "grader_key_file": str(grader["key_file"]) if grader["key_file"] else None,
        "profile": grader["profile"],
        "plan_only": plan_only,
        "changed_only": changed_only,
        "base_ref": base_ref if changed_only else None,
        "changed_paths": changed_paths,
        "source_repo": source_repo,
        "budget": budget.model_dump() if budget.enabled else None,
        "pricing_config": str(pricing_config) if pricing_config else None,
        "hook_counts": {
            "pre_run": len(pre_run_commands),
            "post_grade": len(post_grade_commands),
            "post_run": len(post_run_commands),
        },
        "suites": [],
        "failures": 0,
        "skipped": 0,
        "runs_failed_grading": 0,
        "suites_failed_grading": 0,
        "suites_below_min_pass_rate": 0,
        "min_pass_rate": min_pass_rate,
    }

    if plan_only:
        aggregate["planned_suites"] = 0
        aggregate["planned_cases"] = 0
        for pair in pairs:
            try:
                suite, _ = load_and_validate_suite(root / pair["evals_path"], side_effect_levels=side_effect_levels)
            except EvalSuiteValidationError as e:
                message = str(e)
                if message.startswith("No evals matched side-effect level filter"):
                    aggregate["skipped"] += 1
                    aggregate["suites"].append(
                        {
                            "status": "skipped",
                            "skill": pair["skill"],
                            "skill_dir": pair["skill_dir"],
                            "evals_path": pair["evals_path"],
                            "reason": message,
                        }
                    )
                    continue
                aggregate["failures"] += 1
                aggregate["suites"].append(
                    {
                        "status": "failed",
                        "skill": pair["skill"],
                        "skill_dir": pair["skill_dir"],
                        "evals_path": pair["evals_path"],
                        "error": message,
                    }
                )
                continue

            aggregate["planned_suites"] += 1
            aggregate["planned_cases"] += len(suite.evals)
            aggregate["suites"].append(
                {
                    "status": "planned",
                    "skill": pair["skill"],
                    "skill_dir": pair["skill_dir"],
                    "evals_path": pair["evals_path"],
                    "planned_cases": len(suite.evals),
                }
            )

        aggregate["duration_seconds"] = round(time.time() - started, 1)
        aggregate["clean"] = aggregate["failures"] == 0
        manifest_path = workspace / f"run-all-iteration-{iteration}.json"
        write_json_atomic(manifest_path, aggregate)
        console.print(f"[green]Wrote run-all plan manifest: {manifest_path}[/green]")
        if junit_xml:
            junit_path = _write_run_all_junit(aggregate, junit_xml)
            console.print(f"[green]Wrote JUnit XML report: {junit_path}[/green]")
        if aggregate["failures"]:
            console.print(f"[red]{aggregate['failures']} suite(s) failed validation[/red]")
            raise typer.Exit(1)
        return

    def _suite_result(index: int, pair: dict) -> dict:
        base = {
            "index": index,
            "failures": 0,
            "skipped": 0,
            "runs_failed_grading": 0,
            "suites_failed_grading": 0,
            "suites_below_min_pass_rate": 0,
        }
        skill_path = root / pair["skill_dir"]
        evals_path = root / pair["evals_path"]
        try:
            load_and_validate_suite(evals_path, side_effect_levels=side_effect_levels)
        except EvalSuiteValidationError as e:
            message = str(e)
            if message.startswith("No evals matched side-effect level filter"):
                entry = {
                    "status": "skipped",
                    "skill": pair["skill"],
                    "skill_dir": pair["skill_dir"],
                    "evals_path": pair["evals_path"],
                    "reason": message,
                }
                console.print(f"[yellow]Skipped {pair['skill']}: {message}[/yellow]")
                return {**base, "skipped": 1, "entry": entry}
            entry = {
                "status": "failed",
                "skill": pair["skill"],
                "skill_dir": pair["skill_dir"],
                "evals_path": pair["evals_path"],
                "error": message,
            }
            console.print(f"[red]Validation failed for {pair['skill']}: {message}[/red]")
            return {**base, "failures": 1, "entry": entry}

        console.print(f"[cyan]Running {pair['skill']} ({pair['evals_path']}) [{backend}][/cyan]")
        try:
            req = RunRequest(
                skill_path=skill_path,
                evals_path=evals_path,
                workspace_base=workspace,
                iteration=iteration,
                agents=list(agent_types),
                agent_models=dict(agent_model_map),
                concurrency=concurrency,
                with_baseline=baseline,
                runs=runs,
                side_effect_levels=list(side_effect_levels),
                grader_model=grader["model"],
                grader_base_url=grader["base_url"],
                grader_api=grader["api"],
                grader_key_file=grader["key_file"],
                grader_api_key=grader["api_key"],
                grader_api_key_env=grader["api_key_env"],
                grader_allowed_models=grader["allowed_models"],
                source_repo=source_repo,
                harness_base_url=harness_base_url,
                agent_timeout=agent_timeout,
                agent_max_retries=agent_retries,
                budget=budget,
                pricing=pricing,
                pre_run_commands=list(pre_run_commands),
                post_grade_commands=list(post_grade_commands),
                post_run_commands=list(post_run_commands),
                reasoning_effort=reasoning_effort,
                codex_sandbox=codex_sandbox,
                allow_external_skill_links=allow_external_skill_links,
                allow_insecure_base_url=grader["allow_insecure_base_url"],
                allow_host_exec=allow_host_exec,
                regrade_snapshot=not no_regrade_snapshot,
                keep_workspace=keep_workspace,
                resume=resume,
                force=force,
                base_image=base_image,
                workdir=workdir,
                harbor_bin=harbor_bin,
                jobs_dir=jobs_dir,
                grader_concurrency=max(1, grader_concurrency),
            )
            result_dir = backend_impl.run(req).iteration_dir
        except Exception as e:
            entry = {
                "status": "failed",
                "skill": pair["skill"],
                "skill_dir": pair["skill_dir"],
                "evals_path": pair["evals_path"],
                "error": str(e),
            }
            console.print(f"[red]Run failed for {pair['skill']}: {e}[/red]")
            return {**base, "failures": 1, "entry": entry}

        summary = load_summary(result_dir) or build_summary_from_artifacts(result_dir)
        suite_entry = {
            "status": "ok",
            "skill": pair["skill"],
            "skill_dir": pair["skill_dir"],
            "evals_path": pair["evals_path"],
            "workspace": str(result_dir.parent),
            "iteration_dir": str(result_dir),
        }
        if summary:
            runs_failed_grading = int(summary.get("runs_failed_grading") or 0)
            run_errors_count = len(summary.get("errors") or [])
            base["runs_failed_grading"] = runs_failed_grading
            if run_errors_count:
                base["failures"] = 1
                suite_entry["status"] = "failed"
                console.print(f"[red]{pair['skill']}: {run_errors_count} run(s) errored during execution[/red]")
            elif runs_failed_grading:
                base["suites_failed_grading"] = 1
                suite_entry["status"] = "failed_assertions"
                console.print(f"[yellow]{pair['skill']}: {runs_failed_grading} run(s) had failed assertions[/yellow]")
            suite_entry["summary"] = {
                "planned_cases": len(summary.get("eval_ids") or []),
                "runs_completed": summary.get("runs_completed", 0),
                "runs_failed_grading": runs_failed_grading,
                "errors": run_errors_count,
                "skipped_runs": len(summary.get("skipped_runs") or []),
                "duration_seconds": summary.get("duration_seconds", 0),
                "tokens": summary.get("tokens") or {},
                "cost": summary.get("cost") or {},
                "pass_rates": summary.get("pass_rates") or {},
                "failed_runs": summary.get("failed_runs") or [],
            }
            if min_pass_rate is not None:
                below = {
                    config: rate
                    for config, rate in (summary.get("pass_rates") or {}).items()
                    if rate is not None and rate < min_pass_rate
                }
                suite_entry["summary"]["pass_rates_below_threshold"] = below
                if below:
                    base["suites_below_min_pass_rate"] = 1
                    if suite_entry["status"] == "ok":
                        suite_entry["status"] = "below_threshold"
                    console.print(
                        f"[yellow]{pair['skill']}: pass rate below {min_pass_rate:.0%} for "
                        f"{', '.join(f'{config}={rate:.0%}' for config, rate in sorted(below.items()))}[/yellow]"
                    )
        else:
            console.print(f"[yellow]Warning: no readable summary for {pair['skill']} at {result_dir}[/yellow]")

        return {**base, "entry": suite_entry}

    suite_results: list[dict] = []
    if suite_concurrency == 1:
        suite_results = [_suite_result(index, pair) for index, pair in enumerate(pairs)]
    else:
        with ThreadPoolExecutor(max_workers=suite_concurrency) as executor:
            futures = {executor.submit(_suite_result, index, pair): (index, pair) for index, pair in enumerate(pairs)}
            for future in as_completed(futures):
                index, pair = futures[future]
                try:
                    suite_results.append(future.result())
                except Exception as e:
                    console.print(f"[red]Run failed for {pair['skill']}: {e}[/red]")
                    suite_results.append(
                        {
                            "index": index,
                            "failures": 1,
                            "skipped": 0,
                            "runs_failed_grading": 0,
                            "suites_failed_grading": 0,
                            "suites_below_min_pass_rate": 0,
                            "entry": {
                                "status": "failed",
                                "skill": pair["skill"],
                                "skill_dir": pair["skill_dir"],
                                "evals_path": pair["evals_path"],
                                "error": str(e),
                            },
                        }
                    )

    for result in sorted(suite_results, key=lambda item: item["index"]):
        aggregate["failures"] += result["failures"]
        aggregate["skipped"] += result["skipped"]
        aggregate["runs_failed_grading"] += result["runs_failed_grading"]
        aggregate["suites_failed_grading"] += result["suites_failed_grading"]
        aggregate["suites_below_min_pass_rate"] += result["suites_below_min_pass_rate"]
        aggregate["suites"].append(result["entry"])

    manifest_path = workspace / f"run-all-iteration-{iteration}.json"
    aggregate["duration_seconds"] = round(time.time() - started, 1)
    aggregate["clean"] = (
        aggregate["failures"] == 0
        and aggregate["suites_failed_grading"] == 0
        and aggregate["suites_below_min_pass_rate"] == 0
    )
    write_json_atomic(manifest_path, aggregate)
    console.print(f"[green]Wrote aggregate manifest: {manifest_path}[/green]")
    if junit_xml:
        junit_path = _write_run_all_junit(aggregate, junit_xml)
        console.print(f"[green]Wrote JUnit XML report: {junit_path}[/green]")
    if aggregate["suites_failed_grading"]:
        console.print(
            f"[yellow]{aggregate['suites_failed_grading']} suite(s) had failed assertions "
            f"across {aggregate['runs_failed_grading']} run(s)[/yellow]"
        )
    if aggregate["failures"]:
        console.print(f"[red]{aggregate['failures']} suite(s) failed[/red]")
        raise typer.Exit(1)
    if fail_on_assertions and aggregate["suites_failed_grading"]:
        raise typer.Exit(1)
    if aggregate["suites_below_min_pass_rate"]:
        raise typer.Exit(1)


@app.command(name="rerun-failed")
def rerun_failed(
    manifest_path: Path = typer.Option(..., "--from", "-f", help="Path to run-all-iteration-N.json"),
    workspace: Optional[Path] = typer.Option(
        None,
        "--workspace",
        "-w",
        help="Workspace base for rerun outputs (default: <manifest-dir>/rerun-failed)",
    ),
    output_format: str = typer.Option("shell", "--format", help="Output format: shell, table, or json"),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Print targeted rerun commands without executing them",
    ),
):
    """Execute (or with --dry-run, print) targeted reruns for failed cases from a run-all manifest."""
    if output_format not in ("shell", "table", "json"):
        console.print(f"[red]Unknown format: {output_format}. Choose 'shell', 'table', or 'json'.[/red]")
        raise typer.Exit(1)
    manifest = _load_run_all_manifest_file(manifest_path)
    commands = _failed_rerun_commands(manifest, manifest_path, workspace)

    if not commands:
        if output_format == "json":
            print(
                json.dumps(
                    {"manifest": str(manifest_path), "executed": not dry_run, "commands": [], "results": []},
                    indent=2,
                )
            )
            return
        console.print("[green]No failed eval runs found in manifest[/green]")
        return

    if dry_run:
        if output_format == "json":
            print(json.dumps({"manifest": str(manifest_path), "executed": False, "commands": commands}, indent=2))
            return
        if output_format == "shell":
            for item in commands:
                print(item["command"])
            return
        table = Table(title=f"Failed eval reruns (dry-run) from {manifest_path.name}")
        table.add_column("Skill", style="cyan")
        table.add_column("Eval", style="green")
        table.add_column("Agent", style="magenta")
        table.add_column("Config", style="yellow")
        table.add_column("Command")
        for item in commands:
            table.add_row(item["skill"], item["eval_id"], item["agent"], item["config"], item["command"])
        console.print(table)
        return

    results: list[dict] = []
    any_failed = False
    for item in commands:
        argv = list(item.get("argv") or shlex.split(item["command"])[1:])
        if "--force" not in argv:
            argv.append("--force")
        if output_format == "shell":
            print(item["command"])
        proc = run_cmd(
            [sys.executable, "-m", "agent_skill_eval.cli", *argv],
            timeout=DEFAULT_HARBOR_JOB_TIMEOUT,
        )
        ok = proc.returncode == 0
        if not ok:
            any_failed = True
        results.append(
            {
                "skill": item["skill"],
                "eval_id": item["eval_id"],
                "agent": item["agent"],
                "config": item["config"],
                "command": item["command"],
                "exit_code": proc.returncode,
                "ok": ok,
                "stderr": (proc.stderr or "").strip()[-1000:],
            }
        )

    if output_format == "json":
        print(
            json.dumps(
                {"manifest": str(manifest_path), "executed": True, "commands": commands, "results": results},
                indent=2,
            )
        )
    elif output_format == "table":
        table = Table(title=f"Failed eval reruns from {manifest_path.name}")
        table.add_column("Skill", style="cyan")
        table.add_column("Eval", style="green")
        table.add_column("Agent", style="magenta")
        table.add_column("Config", style="yellow")
        table.add_column("Status")
        table.add_column("Command")
        for res in results:
            status_cell = "[green]ok[/green]" if res["ok"] else f"[red]exit {res['exit_code']}[/red]"
            table.add_row(res["skill"], res["eval_id"], res["agent"], res["config"], status_cell, res["command"])
        console.print(table)
    else:
        succeeded = sum(1 for r in results if r["ok"])
        console.print(
            f"[cyan]Executed {len(results)} rerun(s): {succeeded} succeeded, {len(results) - succeeded} failed[/cyan]"
        )

    if any_failed:
        raise typer.Exit(1)


@app.command(name="trigger-eval")
def trigger_eval(
    skill: Path = typer.Option(..., "--skill", "-s", help="Path to skill directory containing SKILL.md"),
    prompts: Path = typer.Option(..., "--prompts", "-p", help="Path to trigger prompts JSON/JSONL or evals.json"),
    out: Path = typer.Option(
        Path.cwd() / "eval-workspace" / "trigger-eval",
        "--out",
        "-o",
        help="Output directory for trigger-eval.json and trigger-eval.md",
    ),
    agent: str = typer.Option("opencode", "--agent", "-a", help=f"Agent to benchmark: {AGENT_CHOICES}"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Explicit model for the agent"),
    harness_base_url: Optional[str] = typer.Option(None, "--harness-base-url", help="Custom API base URL"),
    profile: Optional[str] = typer.Option(
        None,
        "--profile",
        "-P",
        help="Named profile from ase.toml / ~/.config/agent-skill-eval/config.toml, or built-in 'opencode'",
    ),
    timeout: int = typer.Option(120, "--timeout", help="Per-prompt timeout in seconds"),
    concurrency: int = typer.Option(2, "--concurrency", "-c", help="Concurrent trigger probes"),
    min_precision: Optional[float] = typer.Option(None, "--min-precision", help="Fail if precision falls below this"),
    min_recall: Optional[float] = typer.Option(None, "--min-recall", help="Fail if recall falls below this"),
    allow_external_skill_links: bool = typer.Option(
        False,
        "--allow-external-skill-links",
        help="Allow skill files that symlink outside the skill directory",
    ),
):
    """Benchmark skill trigger precision and recall with 95% Wilson intervals."""
    if not skill.exists():
        console.print(f"[red]Skill path not found: {skill}[/red]")
        raise typer.Exit(1)
    if not prompts.exists():
        console.print(f"[red]Prompts file not found: {prompts}[/red]")
        raise typer.Exit(1)

    agent_type = _parse_agent_type_options([agent])[0]
    resolved_profile = _resolve_cli_profile(profile)
    effective_model = model
    effective_base_url = harness_base_url
    if resolved_profile is not None:
        if effective_model is None:
            effective_model = resolved_profile.agent_models.get(agent_type.value)
        if (
            effective_model is None
            and resolved_profile.grader_source == "opencode"
            and agent_type == AgentType.OPENCODE
        ):
            try:
                ep = resolve_profile_opencode_endpoint(resolved_profile)
            except (FileNotFoundError, ValueError) as e:
                console.print(f"[red]{e}[/red]")
                raise typer.Exit(1)
            if ep is not None:
                effective_model = ep.full_model
        if effective_base_url is None and resolved_profile.harness_base_url:
            effective_base_url = resolved_profile.harness_base_url

    report = run_trigger_eval(
        skill_path=skill,
        prompts_path=prompts,
        out_dir=out,
        agent=agent_type,
        model=effective_model,
        base_url=effective_base_url,
        timeout=timeout,
        concurrency=concurrency,
        allow_external_skill_links=allow_external_skill_links,
    )
    m = report["metrics"]
    table = Table(title=f"Trigger Eval — {report['skill_name']} ({agent_type.value})")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right")
    table.add_row("Cases", str(m["total"]))
    table.add_row("TP / FP / TN / FN", f"{m['tp']} / {m['fp']} / {m['tn']} / {m['fn']}")
    table.add_row("Unknown / Errors", f"{m['unknown']} / {m['errors']}")
    table.add_row("Precision", f"{m['precision']:.1%}" if m["precision"] is not None else "n/a")
    table.add_row("Recall", f"{m['recall']:.1%}" if m["recall"] is not None else "n/a")
    table.add_row("F1", f"{m['f1']:.1%}" if m["f1"] is not None else "n/a")
    console.print(table)
    console.print(f"[green]Wrote {out / 'trigger-eval.json'} and {out / 'trigger-eval.md'}[/green]")

    failed_gate = False
    has_gate = min_precision is not None or min_recall is not None
    if has_gate and (m["errors"] > 0 or m["unknown"] > 0):
        console.print(
            f"[red]Trigger gate failed: {m['errors']} error(s) and {m['unknown']} unknown trigger(s) "
            f"out of {m['total']} case(s)[/red]"
        )
        failed_gate = True
    if min_precision is not None and (m["precision"] is None or m["precision"] < min_precision):
        console.print(f"[red]Precision {m['precision']} below --min-precision {min_precision}[/red]")
        failed_gate = True
    if min_recall is not None and (m["recall"] is None or m["recall"] < min_recall):
        console.print(f"[red]Recall {m['recall']} below --min-recall {min_recall}[/red]")
        failed_gate = True
    if failed_gate:
        raise typer.Exit(1)
