"""Unified execution backend protocol and capability contract."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from agent_skill_eval.models import AgentType, BudgetConfig


@dataclass(frozen=True)
class BackendCapabilities:
    """Explicit capability matrix declared by each execution backend."""

    name: str
    isolated: bool
    supports_resume: bool
    supports_fake_agent: bool
    supports_host_exec: bool
    supports_live_remote: bool
    supports_parallel_arms: bool


@dataclass
class RunRequest:
    """Normalized suite execution request shared across backends."""

    skill_path: Path
    evals_path: Path
    workspace_base: Path
    iteration: int = 1
    agents: list[AgentType] = field(default_factory=lambda: [AgentType.OPENCODE])
    agent_models: dict[AgentType, str | None] = field(default_factory=dict)
    concurrency: int = 1
    with_baseline: bool = True
    runs: int = 1
    eval_ids: list[str] = field(default_factory=list)
    side_effect_levels: list[str] = field(default_factory=list)
    grader_model: str = ""
    grader_base_url: str | None = None
    grader_api: str | None = None
    grader_key_file: Path | None = None
    grader_api_key: str | None = field(default=None, repr=False)
    grader_api_key_env: str | None = None
    grader_allowed_models: tuple[str, ...] | None = None
    source_repo: str | None = None
    harness_base_url: str | None = None
    agent_timeout: int | None = None
    agent_max_retries: int | None = None
    budget: BudgetConfig | None = None
    pricing: dict[str, dict[str, Any]] = field(default_factory=dict)
    pre_run_commands: list[str] = field(default_factory=list)
    post_grade_commands: list[str] = field(default_factory=list)
    post_run_commands: list[str] = field(default_factory=list)
    reasoning_effort: str | None = None
    codex_sandbox: str | None = None
    allow_external_skill_links: bool = False
    allow_insecure_base_url: bool = False
    allow_host_exec: bool = False
    regrade_snapshot: bool = True
    keep_workspace: bool = False
    resume: bool = False
    force: bool = False
    # Harbor-specific options
    base_image: str = "python:3.12-slim"
    workdir: str = "/app"
    task_version: str = "1.0"
    harbor_bin: str | None = None
    jobs_dir: Path | None = None
    agent_api_key_name: str | None = None
    grader_concurrency: int = 4
    use_image_cache: bool | None = None


@dataclass(frozen=True)
class RunResult:
    """Result of executing an eval suite via an ExecutionBackend."""

    iteration_dir: Path
    backend: str


class ExecutionBackend(Protocol):
    """Protocol implemented by HarborBackend and NativeBackend."""

    capabilities: BackendCapabilities

    def validate_request(self, request: RunRequest) -> list[str]:
        """Return a list of capability/configuration error strings (empty if valid)."""
        ...

    def run(self, request: RunRequest) -> RunResult:
        """Execute the eval suite and return the output iteration directory."""
        ...
