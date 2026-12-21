"""Shared CLI parsers, discovery, cleanup, grader config, and rerun helpers."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import tempfile
from pathlib import Path
from typing import Literal, Optional

import typer

from agent_skill_eval.analysis import (
    build_baseline,
    compare_to_baseline,
    read_json,
    render_comparison_markdown,
    write_json,
)
from agent_skill_eval.cli.app import console
from agent_skill_eval.config import (
    OpenCodeEndpoint,
    ProfileConfig,
    resolve_profile,
    resolve_profile_opencode_endpoint,
)
from agent_skill_eval.git_state import safe_git_env
from agent_skill_eval.graders import (
    DEFAULT_GRADER_MODEL,
    GRADER_API_CHAT_COMPLETIONS,
    GRADER_API_RESPONSES,
    GRADER_APIS,
    _grader_api_key_env_names,
    resolve_grader_api,
    validate_base_url,
)
from agent_skill_eval.infra.subprocess import (
    DEFAULT_GIT_NETWORK_TIMEOUT,
    DEFAULT_LOCAL_CMD_TIMEOUT,
    run_cmd,
)
from agent_skill_eval.models import (
    AgentType,
    BudgetConfig,
    CleanupManifest,
)
from agent_skill_eval.validation import (
    EvalSuiteValidationError,
    EvalSuiteValidationReport,
)

AGENT_CHOICES = ", ".join(t.value for t in AgentType)


def _changed_paths_since(root: Path, base_ref: str) -> list[str]:
    result = run_cmd(
        ["git", "diff", "--name-only", f"{base_ref}...HEAD"],
        cwd=root,
        timeout=DEFAULT_LOCAL_CMD_TIMEOUT,
        capture_output=True,
        text=True,
        check=False,
        env=safe_git_env(root),
    )
    if result.returncode != 0:
        stderr = result.stderr if isinstance(result.stderr, str) else ""
        raise EvalSuiteValidationError(stderr.strip() or f"git diff failed for base ref {base_ref!r}")
    stdout = result.stdout if isinstance(result.stdout, str) else ""
    return sorted(line.strip() for line in stdout.splitlines() if line.strip())


def _path_touches_pair(changed_path: str, pair: dict) -> bool:
    skill_dir = str(pair["skill_dir"]).rstrip("/")
    evals_path = str(pair["evals_path"]).rstrip("/") if pair.get("evals_path") else ""
    return bool(
        changed_path == skill_dir
        or changed_path.startswith(f"{skill_dir}/")
        or (evals_path and (changed_path == evals_path or changed_path.startswith(f"{evals_path}/")))
    )


def _filter_pairs_by_changes(pairs: list[dict], changed_paths: list[str]) -> list[dict]:
    return [pair for pair in pairs if any(_path_touches_pair(path, pair) for path in changed_paths)]


def _build_budget_config(
    *,
    max_input_tokens: Optional[int],
    max_non_cached_input_tokens: Optional[int],
    max_output_tokens: Optional[int],
    max_total_tokens: Optional[int],
    max_reasoning_tokens: Optional[int],
    max_cost_usd: Optional[float],
    max_duration_seconds: Optional[float],
    action: str,
) -> BudgetConfig:
    if action not in ("warn", "fail", "stop-suite"):
        console.print(f"[red]Unknown --budget-action: {action}. Choose warn, fail, or stop-suite.[/red]")
        raise typer.Exit(1)
    budget_action: Literal["warn", "fail", "stop-suite"] = action  # type: ignore[assignment]
    return BudgetConfig(
        max_input_tokens=max_input_tokens,
        max_non_cached_input_tokens=max_non_cached_input_tokens,
        max_output_tokens=max_output_tokens,
        max_total_tokens=max_total_tokens,
        max_reasoning_tokens=max_reasoning_tokens,
        max_cost_usd=max_cost_usd,
        max_duration_seconds=max_duration_seconds,
        action=budget_action,
    )


def _agent_model_manifest(agent_model_map: dict[AgentType, str]) -> dict[str, str]:
    return {agent.value: model for agent, model in sorted(agent_model_map.items(), key=lambda item: item[0].value)}


def _resolve_cli_profile(profile_name: Optional[str]) -> Optional[ProfileConfig]:
    """Resolve an optional ``--profile`` name (or ``default_profile`` from config)."""
    name = profile_name if isinstance(profile_name, str) and profile_name.strip() else None
    try:
        return resolve_profile(name)
    except (ValueError, OSError) as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(1)


def _grader_settings(
    *,
    grader_model: Optional[str],
    grader_base_url: Optional[str],
    grader_key_file: Optional[Path],
    grader_api: Optional[str] = None,
    allow_insecure_base_url: bool = False,
    profile: Optional[ProfileConfig] = None,
) -> dict:
    # None means the flag was absent (the Typer default), so an explicit
    # '--grader-model <DEFAULT_GRADER_MODEL>' still wins over profile/env models.
    # '' disables LLM grading and is never overridden.
    model_explicit = isinstance(grader_model, str)
    cli_base_url = grader_base_url if isinstance(grader_base_url, str) and grader_base_url.strip() else None
    key_file = Path(grader_key_file) if isinstance(grader_key_file, (str, Path)) else None
    api_explicit = grader_api if isinstance(grader_api, str) else None
    allow_insecure = allow_insecure_base_url is True

    if api_explicit is not None and api_explicit not in GRADER_APIS:
        allowed = " or ".join(repr(a) for a in GRADER_APIS)
        console.print(f"[red]--grader-api only allows {allowed}; got {api_explicit!r}[/red]")
        raise typer.Exit(1)

    model: str = grader_model if isinstance(grader_model, str) else DEFAULT_GRADER_MODEL
    base_url: str | None = cli_base_url
    effective_api_arg: str | None = api_explicit
    api_key: str | None = None
    api_key_env: str | None = None
    allowed_models: tuple[str, ...] | None = None
    source: str | None = None
    opencode_endpoint: OpenCodeEndpoint | None = None

    if profile is not None:
        if not model_explicit and profile.grader_model is not None:
            model = profile.grader_model
        if base_url is None and profile.grader_base_url:
            base_url = profile.grader_base_url
        if effective_api_arg is None and profile.grader_api:
            effective_api_arg = profile.grader_api
        if key_file is None and profile.grader_key_file:
            key_file = Path(profile.grader_key_file).expanduser()
        if profile.grader_key_env:
            api_key_env = profile.grader_key_env
        if profile.grader_allowed_models:
            allowed_models = tuple(profile.grader_allowed_models)
        if not allow_insecure and profile.allow_insecure_base_url is True:
            allow_insecure = True

        if profile.grader_source == "opencode" and model != "":
            try:
                opencode_endpoint = resolve_profile_opencode_endpoint(profile, cli_base_url=cli_base_url)
            except (FileNotFoundError, ValueError) as e:
                console.print(f"[red]{e}[/red]")
                raise typer.Exit(1)
            if opencode_endpoint is not None:
                if not model_explicit and profile.grader_model is None:
                    model = opencode_endpoint.model_id
                if base_url is None:
                    base_url = opencode_endpoint.base_url
                if effective_api_arg is None:
                    effective_api_arg = opencode_endpoint.api_shape
                api_key = opencode_endpoint.api_key
                source = opencode_endpoint.source

    base_url, api = resolve_grader_api(effective_api_arg, base_url)

    if allowed_models and model and model not in allowed_models:
        allowed_str = ", ".join(repr(m) for m in allowed_models)
        console.print(
            f"[red]Profile {profile.name if profile else ''!r} only allows grader models {allowed_str}; "
            f"got {model!r}[/red]"
        )
        raise typer.Exit(1)

    # In responses mode, RESPONSES_API_MODEL (then AGENTIC_CHAT_MODEL)
    # supplies the model only when neither --grader-model nor a profile gave one.
    if (
        api == GRADER_API_RESPONSES
        and model
        and not model_explicit
        and (profile is None or profile.grader_model is None)
        and opencode_endpoint is None
    ):
        model = os.environ.get("RESPONSES_API_MODEL") or os.environ.get("AGENTIC_CHAT_MODEL") or model

    try:
        validate_base_url(base_url, allow_insecure=allow_insecure, what="grader base URL")
    except ValueError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(1)

    return {
        "model": model,
        "base_url": base_url,
        "api": api,
        "key_file": key_file,
        "api_key": api_key,
        "api_key_env": api_key_env,
        "allowed_models": allowed_models,
        "profile": profile.name if profile else None,
        "source": source,
        "opencode_endpoint": opencode_endpoint,
        "allow_insecure_base_url": allow_insecure,
    }


def _missing_grader_credentials_message(
    key_file: Optional[Path],
    api: Optional[str] = None,
    base_url: Optional[str] = None,
    api_key_env: Optional[str] = None,
) -> str:
    if key_file:
        return f"no readable grader API key file at {key_file}"
    if api_key_env:
        return f"environment variable {api_key_env} is not set"
    names = _grader_api_key_env_names(api, base_url)
    return f"no {' or '.join(names)} set"


CODEX_SANDBOXES = ("read-only", "workspace-write", "danger-full-access")


def _env_truthy(name: str) -> bool:
    value = os.environ.get(name)
    return value is not None and value.strip().lower() not in {"", "0", "false", "no", "off"}


def _validate_codex_sandbox(value: Optional[str]) -> Optional[str]:
    if not isinstance(value, str):
        # Direct calls (tests, library use) pass the Typer OptionInfo default.
        return None
    if value not in CODEX_SANDBOXES:
        allowed = " or ".join(repr(s) for s in CODEX_SANDBOXES)
        console.print(f"[red]--codex-sandbox only allows {allowed}; got {value!r}[/red]")
        raise typer.Exit(1)
    if (
        value == "danger-full-access"
        and (_env_truthy("CI") or _env_truthy("GITHUB_ACTIONS"))
        and os.environ.get("ASE_ALLOW_CODEX_DANGER_SANDBOX") != "1"
    ):
        console.print(
            "[red]Refusing --codex-sandbox danger-full-access in CI. "
            "Set ASE_ALLOW_CODEX_DANGER_SANDBOX=1 to allow it explicitly.[/red]"
        )
        raise typer.Exit(1)
    return value


def _grader_candidate_overlap(grader_model: Optional[str], agent_model_map: dict) -> Optional[str]:
    """Warning text when the judge model matches a candidate model.

    Comparison uses the bare model name (provider prefix stripped), so
    ``muse-ember-1.1`` as grader overlaps an OpenCode candidate configured
    as ``meta/muse-ember-1.1``. A same-family judge can favor its own
    outputs; the numbers stay usable, but they are not independent.
    """
    if not grader_model:
        return None

    def bare(model: object) -> str:
        return str(model).rsplit("/", 1)[-1].lower()

    for agent, model in sorted(agent_model_map.items(), key=lambda item: str(item[0])):
        if model and bare(model) == bare(grader_model):
            agent_name = getattr(agent, "value", str(agent))
            return (
                f"grader model {grader_model!r} matches the {agent_name} candidate model {model!r}; "
                "LLM verdicts may favor the candidate's own outputs. Prefer a different judge model."
            )
    return None


def _apply_analysis_options(
    result_dir: Path,
    write_baseline: Optional[Path],
    compare_baseline: Optional[Path],
) -> None:
    """Write and compare baselines after a run, for either backend."""
    if not write_baseline and not compare_baseline:
        return

    summary_path = result_dir / "summary.json"
    benchmark_path = result_dir / "benchmark.json"
    if not summary_path.is_file() or not benchmark_path.is_file():
        console.print(f"[yellow]No summary/benchmark in {result_dir}; analysis skipped.[/yellow]")
        return
    summary = read_json(summary_path)
    benchmark = read_json(benchmark_path)

    if write_baseline:
        write_json(write_baseline, build_baseline(summary, benchmark))
        console.print(f"[green]Baseline written to {write_baseline}[/green]")

    if compare_baseline:
        if not compare_baseline.is_file():
            console.print(f"[red]Baseline not found: {compare_baseline}[/red]")
            return
        comparison = compare_to_baseline(summary, benchmark, read_json(compare_baseline))
        write_json(result_dir / "comparison.json", comparison)
        markdown = render_comparison_markdown(comparison)
        (result_dir / "comparison.md").write_text(markdown, encoding="utf-8")
        console.print(f"\n[bold]Baseline comparison[/bold] (written to {result_dir / 'comparison.md'})")
        console.print(markdown)


def _parse_agent_type_options(agents: list[str]) -> list[AgentType]:
    agent_types = []
    for agent in agents:
        try:
            agent_types.append(AgentType(agent))
        except ValueError:
            console.print(f"[red]Unknown agent: {agent}. Choose from: {AGENT_CHOICES}[/red]")
            raise typer.Exit(1)
    return agent_types


def _parse_agent_models(specs: list[str], agent_types: list[AgentType]) -> dict[AgentType, str]:
    """Parse repeated ``--agent-model`` values into an AgentType -> model map.

    Accepts ``agent=model`` to target one agent, or a bare ``model`` that
    applies to every selected agent.
    """
    mapping: dict[AgentType, str] = {}
    for spec in specs:
        if "=" in spec:
            agent_str, model = spec.split("=", 1)
            try:
                agent = AgentType(agent_str.strip())
            except ValueError:
                console.print(f"[red]Unknown agent in --agent-model '{spec}'. Choose from: {AGENT_CHOICES}[/red]")
                raise typer.Exit(1)
            if not model.strip():
                console.print(f"[red]Empty model in --agent-model '{spec}'[/red]")
                raise typer.Exit(1)
            mapping[agent] = model.strip()
        else:
            if not spec.strip():
                console.print(f"[red]Empty model in --agent-model '{spec}'[/red]")
                raise typer.Exit(1)
            for agent in agent_types:
                mapping.setdefault(agent, spec.strip())
    return mapping


def _load_pricing_config(path: Optional[Path]) -> dict[str, dict]:
    """Load a ``--pricing-config`` file: ``{model_id: {rate_field: usd_per_token}}``.

    Rate fields mirror OpenRouter's pricing schema: ``prompt``, ``completion``,
    ``input_cache_read``, ``input_cache_write``.
    """
    if path is None:
        return {}
    if not path.exists():
        console.print(f"[red]Pricing config not found: {path}[/red]")
        raise typer.Exit(1)
    if not path.is_file():
        console.print(f"[red]Pricing config {path} is not a file[/red]")
        raise typer.Exit(1)
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError as e:
        console.print(f"[red]Invalid JSON in pricing config {path}: {e}[/red]")
        raise typer.Exit(1)
    if not isinstance(data, dict) or not all(isinstance(v, dict) for v in data.values()):
        console.print(f"[red]Pricing config {path} must map model ids to rate objects[/red]")
        raise typer.Exit(1)
    return data


def _is_safe_cleanup_workspace(ws: Path, allowed_roots: tuple[Path, ...]) -> bool:
    """Ensure a path listed in cleanup.json is a real eval workspace under an allowed root."""
    if not ws.name.startswith("agent-skill-eval-"):
        return False
    if ws.is_symlink() or not ws.exists() or not ws.is_dir():
        return False
    resolved = ws.resolve()
    return any(resolved != root.resolve() and resolved.is_relative_to(root.resolve()) for root in allowed_roots)


def _cleanup_iteration(iteration_dir: Path, workspace_base: Path) -> None:
    """Clean up only artifacts recorded for this iteration's cleanup manifest.

    Reads ``cleanup.json`` from the iteration dir. If the manifest is missing,
    we do NOT touch remote state (no "delete all branches" or "close all review
    requests" inference). We also do NOT glob-delete unrecorded ``agent-skill-eval-*``
    workspaces under the workspace base, because those may belong to other
    runs or manual debugging. The only workspaces removed are those listed
    in the manifest.
    """
    manifest = _load_manifest(iteration_dir)

    merge_requests = manifest.merge_request_numbers if manifest else []
    pull_requests = manifest.pr_numbers if manifest else []
    if manifest and (manifest.remote_branches or pull_requests or merge_requests):
        _cleanup_manifest(manifest, source_repo=manifest.source_repo)
    elif manifest is None and iteration_dir.exists():
        console.print(
            f"  [yellow]No cleanup.json in {iteration_dir}; skipping source repo cleanup "
            f"and unrecorded workspace deletion[/yellow]"
        )

    if manifest:
        allowed_roots = (workspace_base, iteration_dir.parent, iteration_dir.parent.parent, Path(tempfile.gettempdir()))
        for ws_path in manifest.workspaces:
            ws = Path(ws_path)
            if _is_safe_cleanup_workspace(ws, allowed_roots):
                shutil.rmtree(ws)
                console.print(f"  [dim]Removed {ws.name}[/dim]")
            elif ws.exists() or ws.is_symlink():
                console.print(f"  [yellow]Refusing to remove unsafe workspace path from cleanup.json: {ws}[/yellow]")


def _load_manifest(iteration_dir: Path) -> Optional[CleanupManifest]:
    manifest_path = iteration_dir / "cleanup.json"
    if not manifest_path.exists():
        return None
    try:
        data = json.loads(manifest_path.read_text())
        return CleanupManifest(**data)
    except (json.JSONDecodeError, ValueError) as e:
        console.print(f"  [red]Could not parse cleanup.json: {e}[/red]")
        return None


def _cleanup_manifest(manifest: CleanupManifest, source_repo: Optional[str]) -> None:
    if not source_repo:
        return

    provider = manifest.source_repo_provider or ("github" if manifest.source_repo_slug else None)
    project = manifest.source_repo_project or manifest.source_repo_slug
    if not project:
        return

    for pr_number in manifest.pr_numbers:
        if provider == "github":
            _close_github_pr(pr_number, project)
        elif provider == "gitlab":
            _close_gitlab_mr(pr_number, project)
        else:
            console.print(f"  [yellow]Unknown provider; cannot close review #{pr_number}[/yellow]")

    for mr_number in manifest.merge_request_numbers:
        if mr_number in manifest.pr_numbers:
            continue
        if provider == "gitlab":
            _close_gitlab_mr(mr_number, project)
        else:
            console.print(f"  [yellow]Merge request cleanup is only supported for GitLab: !{mr_number}[/yellow]")

    for branch in manifest.remote_branches:
        if (
            not source_repo
            or source_repo.strip().startswith("-")
            or source_repo.strip().lower().startswith("ext::")
            or branch.startswith("-")
        ):
            console.print(f"  [yellow]Skipping unsafe cleanup push for branch {branch!r}[/yellow]")
            continue
        # Keep global config (credentials) but disable repo-executable
        # config and ext transports per-command, as for clone.
        result = run_cmd(
            [
                "git",
                "-c",
                "core.fsmonitor=",
                "-c",
                "core.hooksPath=/dev/null",
                "-c",
                "protocol.ext.allow=never",
                "push",
                source_repo,
                "--delete",
                branch,
            ],
            timeout=DEFAULT_GIT_NETWORK_TIMEOUT,
            capture_output=True,
            text=True,
        )
        if result.returncode == 0:
            console.print(f"  [dim]Deleted branch {branch}[/dim]")
        else:
            stderr = result.stderr if isinstance(result.stderr, str) else ""
            console.print(f"  [yellow]Could not delete branch {branch}: {stderr.strip() or 'unknown error'}[/yellow]")


def _close_github_pr(pr_number: int, project: str) -> None:
    result = run_cmd(
        ["gh", "pr", "close", str(pr_number), "--repo", project],
        timeout=DEFAULT_LOCAL_CMD_TIMEOUT,
        capture_output=True,
        text=True,
    )
    if result.returncode == 0:
        console.print(f"  [dim]Closed PR #{pr_number}[/dim]")
    else:
        stderr = result.stderr if isinstance(result.stderr, str) else ""
        console.print(f"  [yellow]Could not close PR #{pr_number}: {stderr.strip() or 'unknown error'}[/yellow]")


def _close_gitlab_mr(mr_number: int, project: str) -> None:
    result = run_cmd(
        ["glab", "mr", "close", str(mr_number), "-R", project],
        timeout=DEFAULT_LOCAL_CMD_TIMEOUT,
        capture_output=True,
        text=True,
    )
    if result.returncode == 0:
        console.print(f"  [dim]Closed MR !{mr_number}[/dim]")
    else:
        stderr = result.stderr if isinstance(result.stderr, str) else ""
        console.print(f"  [yellow]Could not close MR !{mr_number}: {stderr.strip() or 'unknown error'}[/yellow]")


def _shell_command(args: list[str]) -> str:
    return " ".join(shlex.quote(part) for part in args)


def _append_manifest_rerun_context(args: list[str], manifest: dict, agent: str) -> None:
    if manifest.get("backend"):
        args.extend(["--backend", str(manifest["backend"])])
    if manifest.get("backend") == "harbor":
        if manifest.get("harbor_base_image"):
            args.extend(["--harbor-base-image", str(manifest["harbor_base_image"])])
        if manifest.get("harbor_workdir"):
            args.extend(["--harbor-workdir", str(manifest["harbor_workdir"])])
        if manifest.get("harbor_bin"):
            args.extend(["--harbor-bin", str(manifest["harbor_bin"])])
        if manifest.get("harbor_jobs_dir"):
            args.extend(["--harbor-jobs-dir", str(manifest["harbor_jobs_dir"])])
    agent_models = manifest.get("agent_models") or {}
    model = agent_models.get(agent)
    if model:
        args.extend(["--agent-model", f"{agent}={model}"])
    if manifest.get("reasoning_effort"):
        args.extend(["--reasoning-effort", str(manifest["reasoning_effort"])])
    if manifest.get("harness_base_url"):
        args.extend(["--harness-base-url", str(manifest["harness_base_url"])])
    if manifest.get("timeout") is not None:
        args.extend(["--timeout", str(manifest["timeout"])])
    if manifest.get("retries") is not None:
        args.extend(["--retries", str(manifest["retries"])])
    if manifest.get("grader_model") is not None:
        args.extend(["--grader-model", str(manifest["grader_model"])])
    if manifest.get("grader_base_url"):
        args.extend(["--grader-base-url", str(manifest["grader_base_url"])])
    if manifest.get("grader_api"):
        args.extend(["--grader-api", str(manifest["grader_api"])])
    else:
        # Pre-field manifests were graded over Chat Completions; pin that
        # shape instead of letting the current environment infer another.
        args.extend(["--grader-api", GRADER_API_CHAT_COMPLETIONS])
    if manifest.get("grader_key_file"):
        args.extend(["--grader-key-file", str(manifest["grader_key_file"])])
    if manifest.get("grader_openwebui"):
        raise ValueError(
            "Legacy manifest used removed '--grader-openwebui'; migrate to a named profile in "
            "ase.toml or ~/.config/agent-skill-eval/config.toml (for example '--profile openwebui')."
        )
    if manifest.get("profile"):
        args.extend(["--profile", str(manifest["profile"])])
    if manifest.get("source_repo"):
        args.extend(["--source-repo", str(manifest["source_repo"])])
    if manifest.get("pricing_config"):
        args.extend(["--pricing-config", str(manifest["pricing_config"])])

    budget = manifest.get("budget") or {}
    budget_flags = [
        ("max_input_tokens", "--max-input-tokens-per-case"),
        ("max_non_cached_input_tokens", "--max-non-cached-input-tokens-per-case"),
        ("max_output_tokens", "--max-output-tokens-per-case"),
        ("max_reasoning_tokens", "--max-reasoning-tokens-per-case"),
        ("max_total_tokens", "--max-total-tokens-per-case"),
        ("max_cost_usd", "--max-cost-per-case"),
        ("max_duration_seconds", "--max-duration-per-case"),
    ]
    budget_enabled = False
    for field, flag in budget_flags:
        if budget.get(field) is not None:
            args.extend([flag, str(budget[field])])
            budget_enabled = True
    if budget_enabled and budget.get("action"):
        args.extend(["--budget-action", str(budget["action"])])


def _failed_rerun_commands(manifest: dict, manifest_path: Path, workspace: Path | None) -> list[dict]:
    root = Path(manifest.get("root") or ".")
    rerun_workspace = workspace or (manifest_path.parent / "rerun-failed")
    commands: list[dict] = []
    for suite in manifest.get("suites", []):
        summary = suite.get("summary") or {}
        skill_dir = suite.get("skill_dir")
        evals_path = suite.get("evals_path")
        if not skill_dir or not evals_path:
            continue
        for failed in summary.get("failed_runs") or []:
            eval_id = failed.get("eval_id")
            agent = failed.get("agent")
            if eval_id is None or not agent:
                continue
            with_skill = bool(failed.get("with_skill", True))
            args = [
                "agent-skill-eval",
                "run",
                "--skill",
                str(root / skill_dir),
                "--evals",
                str(root / evals_path),
                "--agent",
                str(agent),
                "--workspace",
                str(rerun_workspace),
                "--eval-id",
                str(eval_id),
            ]
            _append_manifest_rerun_context(args, manifest, str(agent))
            if with_skill:
                args.append("--no-baseline")
            commands.append(
                {
                    "skill": suite.get("skill", ""),
                    "eval_id": str(eval_id),
                    "agent": str(agent),
                    "config": "with_skill" if with_skill else "without_skill",
                    "workspace": str(rerun_workspace),
                    "argv": args[1:],
                    "command": _shell_command(args),
                    "failed_assertions": failed.get("failed_assertions") or [],
                }
            )
    return commands


def _print_validation_report(report: EvalSuiteValidationReport) -> None:
    selected = " (selected by --eval-id)" if report.selected_by_eval_id else ""
    console.print(
        f"[green]Valid: {report.selected_eval_count} eval(s) for skill '{report.skill_name}'{selected}[/green]"
    )
    if report.side_effect_counts:
        side_effects = ", ".join(f"{level}={count}" for level, count in sorted(report.side_effect_counts.items()))
        console.print(f"[cyan]Side-effect levels: {side_effects}[/cyan]")
    llm_assertions = report.llm_assertions
    if llm_assertions:
        console.print(
            f"[yellow]{len(llm_assertions)}/{report.total_assertions} assertion(s) match no deterministic "
            f"pattern and will be graded by the LLM rubric (needs an API key; verdicts can vary):[/yellow]"
        )
        for item in llm_assertions:
            console.print(f"  [dim]{item.eval_id}: {item.assertion}[/dim]")
    elif report.total_assertions:
        console.print(f"[green]All {report.total_assertions} assertion(s) match deterministic patterns[/green]")
    if report.strict_warnings:
        console.print("[yellow]Strict eval design warnings:[/yellow]")
        for warning in report.strict_warnings:
            console.print(f"  [yellow]- {warning}[/yellow]")


def _ensure_output_format(output_format: str) -> None:
    if output_format not in {"table", "json"}:
        console.print(f"[red]Unknown output format: {output_format}. Choose from: table, json[/red]")
        raise typer.Exit(1)
