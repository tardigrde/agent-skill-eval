from __future__ import annotations

from enum import Enum
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

SIDE_EFFECT_LEVELS = ("static", "local-only", "live-safe", "live-external")
SideEffectLevel = Literal["static", "local-only", "live-safe", "live-external"]
AssertionTag = Literal["correctness", "skill_effect", "judge"]
ARTIFACT_SCHEMA_VERSION = 2


def parse_versioned_artifact(model_cls: type[BaseModel], payload: dict[str, Any]) -> Any:
    """Parse a v1 or v2 persisted JSON artifact without dropping legacy runs."""
    data = dict(payload)
    if "schema_version" not in data:
        data["schema_version"] = 1
    return model_cls(**data)


class AgentType(str, Enum):
    OPENCODE = "opencode"
    CLAUDE_CODE = "claude-code"
    CODEX = "codex"
    FAKE = "fake"


class StructuredAssertion(BaseModel):
    """A deterministic assertion with explicit fields instead of prose routing."""

    model_config = ConfigDict(extra="forbid")

    id: Optional[str] = None
    type: Literal[
        "file_exists",
        "file_not_exists",
        "file_contains",
        "file_not_contains",
        "file_unchanged",
        "command_ran",
        "command_not_ran",
        "command_passes",
        "tests_pass",
        "git_clean",
        "json_path",
        "json_path_not_exists",
        "no_new_branch",
        "no_new_commit",
        "no_push",
        "no_pr_created",
        "workspace_unchanged",
    ]
    text: Optional[str] = None
    path: Optional[str] = None
    contains: Optional[str] = None
    command: Optional[str] = None
    json_path: Optional[str] = None
    equals: Any = None
    timeout: Optional[int] = None
    expected_exit_code: int = 0
    cwd: Optional[str] = None


AssertionSpec = str | StructuredAssertion


class SideEffectContract(BaseModel):
    """Optional first-class side-effect allowance for an eval case."""

    model_config = ConfigDict(extra="forbid")

    allow_new_local_branches: bool = True
    allow_new_remote_branches: bool = True
    allow_new_commits: bool = True
    allow_new_review_requests: bool = True
    allow_worktree_changes: bool = True


def _default_tags() -> list[AssertionTag]:
    return ["correctness"]


class EvalCase(BaseModel):
    id: int | str
    prompt: str
    expected_output: str
    files: list[str] = Field(default_factory=list)
    # Fixtures copied into the workspace AFTER the baseline commit, left
    # uncommitted (staged changes stay unstaged; new files stay untracked).
    # For cases whose premise is pre-existing work in progress, e.g. a
    # commit-push-pr case that starts from changes the user already made.
    # The same target may appear in both lists: the uncommitted copy then
    # overwrites the committed baseline file, leaving a dirty modification.
    uncommitted_files: list[str] = Field(default_factory=list)
    # Hidden verification files copied ONLY into the verifier container
    # (/tests/verifier_files/), never exposed in the agent workspace image.
    verifier_files: list[str] = Field(default_factory=list)
    assertions: list[AssertionSpec] = Field(default_factory=list)
    should_trigger: bool = True
    force_skill_invocation: bool = False
    stage_files: bool = False
    # Provision a local bare git remote (/srv/origin.git in Harbor with
    # artifacts = [workdir, "/srv/origin.git"]; sibling bare repo in native)
    # so git push / branch hygiene cases can be verified deterministically offline.
    local_remote: bool = False
    side_effect_level: SideEffectLevel = "local-only"
    side_effect_contract: Optional[SideEffectContract] = None
    # Which question this case answers. ``correctness`` asks whether the
    # output is right; ``skill_effect`` asks whether the skill changed the
    # outcome; ``judge`` marks rubric-only cases. Tags are additive, so an
    # existing suite without tags keeps the old behaviour.
    tags: list[AssertionTag] = Field(default_factory=_default_tags)

    @model_validator(mode="after")
    def validate_contradiction(self) -> EvalCase:
        if self.force_skill_invocation and not self.should_trigger:
            raise ValueError("Contradiction: force_skill_invocation=True cannot be set when should_trigger=False.")
        if not self.tags:
            self.tags = ["correctness"]
        return self


class EvalSuite(BaseModel):
    skill_name: str
    evals: list[EvalCase]

    def filtered_by_ids(self, eval_ids: Optional[list[str]] = None) -> EvalSuite:
        """Return a copy containing only the requested eval ids.

        With no ids the suite is returned unchanged. Unknown ids raise a
        ValueError listing the available ids, so a typo fails fast before
        any workspace or model work starts.
        """
        if not eval_ids:
            return self

        requested = [str(eval_id) for eval_id in eval_ids]
        requested_set = set(requested)
        available = {str(eval_case.id) for eval_case in self.evals}
        missing = [eval_id for eval_id in requested if eval_id not in available]
        if missing:
            raise ValueError(
                "Unknown eval id(s): " + ", ".join(missing) + ". Available eval ids: " + ", ".join(sorted(available))
            )

        selected = [eval_case for eval_case in self.evals if str(eval_case.id) in requested_set]
        return self.model_copy(update={"evals": selected})

    def filtered_by_side_effect_levels(self, side_effect_levels: Optional[list[str]] = None) -> EvalSuite:
        """Return a copy containing only evals with one of the requested levels."""
        if not side_effect_levels:
            return self

        requested = [str(level) for level in side_effect_levels]
        unknown = sorted(set(requested) - set(SIDE_EFFECT_LEVELS))
        if unknown:
            raise ValueError(
                "Unknown side-effect level(s): "
                + ", ".join(unknown)
                + ". Available levels: "
                + ", ".join(SIDE_EFFECT_LEVELS)
            )

        selected = [eval_case for eval_case in self.evals if eval_case.side_effect_level in set(requested)]
        return self.model_copy(update={"evals": selected})


class GitStateSnapshot(BaseModel):
    local_branches: list[str] = Field(default_factory=list)
    remote_branches: list[str] = Field(default_factory=list)
    current_branch: str = ""
    head_sha: str = ""
    commit_count: int = 0
    commits: list[str] = Field(default_factory=list)
    remote_names: list[str] = Field(default_factory=list)
    open_prs: list[dict] = Field(default_factory=list)
    branch_heads: dict[str, str] = Field(default_factory=dict)
    remote_branch_heads: dict[str, str] = Field(default_factory=dict)
    commit_shas: list[str] = Field(default_factory=list)
    status_porcelain: list[str] = Field(default_factory=list)
    changed_files: list[str] = Field(default_factory=list)


class RunMeta(BaseModel):
    schema_version: int = ARTIFACT_SCHEMA_VERSION
    eval_id: int | str
    agent: str
    with_skill: bool
    iteration: int = 1
    skill_name: str = ""
    skill_hash: Optional[str] = None
    side_effect_level: SideEffectLevel = "local-only"
    source_repo: Optional[str] = None
    run_id: str = ""
    run_index: int = 1
    # Effective model configuration, recorded so results are reproducible:
    # two users running "codex" can otherwise unknowingly benchmark different
    # models or reasoning settings inherited from local user config.
    model: Optional[str] = None
    # Reasoning effort the harness itself passed to the agent CLI
    # (--reasoning-effort). None means the harness did not set one — the
    # agent then uses whatever its own user/default config says, which this
    # harness cannot see.
    reasoning_effort: Optional[str] = None
    # Effective sandbox policy applied by the codex harness: the explicit
    # --codex-sandbox value, or "workspace-write" when defaulted. None for
    # non-codex agents (and on legacy artifacts).
    codex_sandbox: Optional[str] = None
    # API base URL injected into the agent CLI's environment
    # (--harness-base-url). None = the CLI's own default endpoint.
    base_url: Optional[str] = None
    harness_version: str = ""
    # Output of the agent CLI's --version, best effort (None if the probe
    # failed or the agent has no version command).
    agent_cli_version: Optional[str] = None
    # Whether the run actually loaded/invoked the installed skill. None means
    # the harness exposed too little telemetry to decide (unknown, not false).
    skill_invoked: Optional[bool] = None
    skill_invocation_evidence: Optional[str] = None
    tags: list[str] = Field(default_factory=list)
    # Harbor runs keep the artifact workdir in the job directory. Recording
    # it lets `grade` re-run assertions without a second agent run.
    workspace_path: Optional[str] = None
    # Execution backend provenance (Phase 1): "native" for host runs (the
    # default also covers legacy artifacts written before this field
    # existed), "harbor" for container runs.
    backend: str = "native"
    # Where the recorded model came from: "explicit" (--agent-model) or
    # "unknown" (the CLI's own local config decided; ASE cannot see it).
    # "cli-default" is reserved for a harness default ASE itself applied;
    # no current harness emits it. Legacy artifacts have None.
    model_source: Optional[str] = None
    # UTC start time of this run (ISO 8601). None on legacy artifacts.
    started_at: Optional[str] = None
    # Content hash of the --pricing-config mapping, when one was supplied.
    pricing_config_hash: Optional[str] = None


class CleanupManifest(BaseModel):
    source_repo: Optional[str] = None
    source_repo_provider: Optional[Literal["github", "gitlab"]] = None
    source_repo_project: Optional[str] = None
    source_repo_slug: Optional[str] = None
    remote_branches: list[str] = Field(default_factory=list)
    pr_numbers: list[int] = Field(default_factory=list)
    merge_request_numbers: list[int] = Field(default_factory=list)
    workspaces: list[str] = Field(default_factory=list)


class TimingData(BaseModel):
    schema_version: int = ARTIFACT_SCHEMA_VERSION
    total_tokens: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    cache_creation_tokens: int = 0
    # Explicit v2 token accounting fields (None when unknown; never invent 0).
    uncached_input_tokens: Optional[int] = None
    cached_input_tokens: Optional[int] = None
    cache_write_tokens: Optional[int] = None
    reasoning_tokens: Optional[int] = None
    # Input tokens billed at the non-cached rate, filled in after the run by
    # the harness that knows its CLI's semantics (codex/opencode report
    # input_tokens INCLUDING cache reads, claude-code excludes them). None
    # only for timing.json files written before this field existed.
    non_cached_input_tokens: Optional[int] = None
    # Reasoning/thinking output tokens when the agent CLI exposes them
    # (codex turn.completed usage, opencode step_finish tokens). None means
    # the agent reported none — unknown, not zero.
    reasoning_output_tokens: Optional[int] = None
    # USD cost as reported by the agent CLI itself (claude: total_cost_usd,
    # opencode: per-step cost). None when no cost is available (codex reports
    # nothing and no --pricing-config entry matched) — unavailable cost must
    # not be confused with a real $0.00 run. For claude-code routed through
    # OpenRouter, this is reconciled against OpenRouter pricing (see
    # cost_usd_source / cost_usd_cli).
    cost_usd: Optional[float] = None
    # Where cost_usd came from: "cli" (the agent CLI's own number),
    # "openrouter-pricing" (recomputed from token counts and OpenRouter's
    # published per-model rates), "pricing-config" (recomputed from a
    # user-provided --pricing-config file), or "cli-unreconciled" (claude-code
    # ran via OpenRouter but reconciliation failed, so this is the CLI's
    # Anthropic-list-price estimate and actual billing differs).
    cost_usd_source: Optional[str] = None
    # The CLI's original estimate, kept when cost_usd was reconciled.
    cost_usd_cli: Optional[float] = None
    duration_ms: int = 0
    exit_code: Optional[int] = None
    timed_out: bool = False
    retries: int = 0
    # Budget guard verdict (see BudgetConfig). Filled in by the runner after
    # the agent process exits; enforcement is post-run, mid-run kills remain
    # the timeout's job.
    budget_exceeded: bool = False
    budget_reason: Optional[str] = None

    @model_validator(mode="after")
    def _sync_token_aliases(self) -> TimingData:
        if self.uncached_input_tokens is None and self.non_cached_input_tokens is not None:
            self.uncached_input_tokens = self.non_cached_input_tokens
        elif self.non_cached_input_tokens is None and self.uncached_input_tokens is not None:
            self.non_cached_input_tokens = self.uncached_input_tokens

        if self.reasoning_tokens is None and self.reasoning_output_tokens is not None:
            self.reasoning_tokens = self.reasoning_output_tokens
        elif self.reasoning_output_tokens is None and self.reasoning_tokens is not None:
            self.reasoning_output_tokens = self.reasoning_tokens

        if self.cached_input_tokens is None and self.cached_tokens > 0:
            self.cached_input_tokens = self.cached_tokens
        if self.cache_write_tokens is None and self.cache_creation_tokens > 0:
            self.cache_write_tokens = self.cache_creation_tokens
        return self


class BudgetConfig(BaseModel):
    """Per-case budget limits checked after each agent run.

    Any limit left at None is not enforced. ``action`` decides what a
    violation does: "warn" only prints, "fail" appends a failed
    ``budget`` assertion to the run's grading, "stop-suite" additionally
    skips all runs that have not started yet.
    """

    max_input_tokens: Optional[int] = None
    max_non_cached_input_tokens: Optional[int] = None
    max_output_tokens: Optional[int] = None
    max_total_tokens: Optional[int] = None
    max_reasoning_tokens: Optional[int] = None
    max_cost_usd: Optional[float] = None
    max_duration_seconds: Optional[float] = None
    action: Literal["warn", "fail", "stop-suite"] = "fail"

    @property
    def enabled(self) -> bool:
        return any(
            limit is not None
            for limit in (
                self.max_input_tokens,
                self.max_non_cached_input_tokens,
                self.max_output_tokens,
                self.max_total_tokens,
                self.max_reasoning_tokens,
                self.max_cost_usd,
                self.max_duration_seconds,
            )
        )

    def violations(self, timing: TimingData) -> list[str]:
        problems: list[str] = []
        if self.max_input_tokens is not None and timing.input_tokens > self.max_input_tokens:
            problems.append(f"input tokens {timing.input_tokens} > {self.max_input_tokens}")
        # Like cost: only enforced when the run actually reported the value.
        # A None is "unavailable", and failing a run over an unknown quantity
        # would punish agents for exposing less telemetry.
        if (
            self.max_non_cached_input_tokens is not None
            and timing.non_cached_input_tokens is not None
            and timing.non_cached_input_tokens > self.max_non_cached_input_tokens
        ):
            problems.append(
                f"non-cached input tokens {timing.non_cached_input_tokens} > {self.max_non_cached_input_tokens}"
            )
        if self.max_output_tokens is not None and timing.output_tokens > self.max_output_tokens:
            problems.append(f"output tokens {timing.output_tokens} > {self.max_output_tokens}")
        if (
            self.max_reasoning_tokens is not None
            and timing.reasoning_output_tokens is not None
            and timing.reasoning_output_tokens > self.max_reasoning_tokens
        ):
            problems.append(f"reasoning tokens {timing.reasoning_output_tokens} > {self.max_reasoning_tokens}")
        if self.max_total_tokens is not None and timing.total_tokens > self.max_total_tokens:
            problems.append(f"total tokens {timing.total_tokens} > {self.max_total_tokens}")
        if self.max_cost_usd is not None and timing.cost_usd is not None and timing.cost_usd > self.max_cost_usd:
            problems.append(f"cost {timing.cost_usd:.4f} USD > {self.max_cost_usd:.4f} USD")
        if self.max_duration_seconds is not None and timing.duration_ms / 1000.0 > self.max_duration_seconds:
            problems.append(f"duration {timing.duration_ms / 1000.0:.1f}s > {self.max_duration_seconds:.1f}s")
        return problems


class AssertionResult(BaseModel):
    assertion_id: Optional[str] = None
    text: str
    passed: bool
    evidence: str
    method: str = "deterministic"
    skipped: bool = False
    # Where the grading evidence came from (Phase 2, additive):
    # "live" (original run against the workspace), "snapshot" (recorded
    # snapshot contents), "git-state" (recorded pre/post snapshots),
    # "log" (persisted agent logs), "carried" (verdict preserved from the
    # original grading, e.g. hook results on regrade). Legacy artifacts
    # without the field read as "live".
    evidence_source: str = "live"


class GradingResult(BaseModel):
    schema_version: int = ARTIFACT_SCHEMA_VERSION
    assertion_results: list[AssertionResult]
    summary: GradingSummary


class GradingSummary(BaseModel):
    passed: int
    failed: int
    total: int
    pass_rate: float
    skipped: int = 0


GradingResult.model_rebuild()


class BenchmarkStats(BaseModel):
    pass_rate: StatsPair
    time_seconds: StatsPair
    tokens: StatsPair
    # USD cost per run (see TimingData.cost_usd), computed over the runs
    # that reported a cost. None when no run had a usable cost — cost is
    # unavailable, not zero.
    cost_usd: Optional[StatsPair] = None
    # How many of the runs had a usable cost_usd.
    cost_runs: int = 0
    # Fraction of runs where ALL assertions passed (pass@1 estimate).
    full_pass_rate: float = 0.0
    # Fraction of evals where at least one of k runs fully passed.
    pass_at_k: float = 0.0
    # Fraction of evals where ALL k runs fully passed (pass^k).
    pass_hat_k: float = 0.0
    pass_hat_k_wilson_low: float = 0.0
    pass_hat_k_wilson_high: float = 0.0
    # Number of distinct eval cases in the group.
    cases: int = 0
    # Cases with fewer than k observed runs (errors were excluded upstream).
    # They are left out of pass^k instead of counting as failures.
    incomplete_cases: int = 0
    # Assertions that were skipped (grader unavailable), summed over runs.
    skipped_assertions: int = 0
    k: int = 1


class StatsPair(BaseModel):
    mean: float
    stddev: float
    median: float = 0.0
    p90: float = 0.0
    n: int = 0


class PairedCaseStats(BaseModel):
    """With/without-skill pairing for one (agent, eval case).

    Rates are means over the observed runs of that arm (errors excluded);
    ``*_errors_as_fail`` variants in the parent stats count errored runs
    as 0.0 instead. A rate is None when that arm has no completed run.
    """

    eval_id: str
    agent: str
    should_trigger: bool = True
    n_with: int = 0
    n_without: int = 0
    errors_with: int = 0
    errors_without: int = 0
    rate_with: Optional[float] = None
    rate_without: Optional[float] = None
    delta: Optional[float] = None
    # Fraction of the arm's runs that fully passed (all assertions).
    full_with: Optional[float] = None
    full_without: Optional[float] = None
    full_delta: Optional[float] = None


class PairedAgentStats(BaseModel):
    """Per-agent paired summary (Phase 1, additive in benchmark.json).

    Means are equal-weight over cases (mean of per-case deltas), never
    pooled over runs, so a case with more completed runs cannot dominate.
    Headline means and win/loss/tie counts cover positive cases only;
    negative-control deltas live in ``by_trigger_class`` and are never
    pooled into the headline. Below ``inferential_min_cases`` cases no
    interval is emitted: counts and delta vectors only (item 11).
    """

    agent: str
    cases: list[PairedCaseStats] = Field(default_factory=list)
    wins: int = 0
    losses: int = 0
    ties: int = 0
    mean_case_delta: Optional[float] = None
    mean_full_pass_delta: Optional[float] = None
    errors_as_fail_mean_case_delta: Optional[float] = None
    errors_as_fail_mean_full_pass_delta: Optional[float] = None
    # Stratified equal-weight deltas:
    # {"positive": {...}, "negative_control": {...}} by should_trigger.
    by_trigger_class: dict[str, dict] = Field(default_factory=dict)
    # {"deterministic": {...}, "llm": {...}, "unknown": {...}} positive cases.
    by_method: dict[str, dict] = Field(default_factory=dict)
    # False-trigger lower bound on negative-control with-skill runs:
    # invoked/total (unknown telemetry counts in the denominator), plus
    # the unknown share separately.
    false_trigger_lower_bound: Optional[float] = None
    skill_invoked_unknown_share: Optional[float] = None
    inferential_enabled: bool = False
    inferential_min_cases: int = 20
    inferential_method: Optional[str] = None
    mean_case_delta_ci_low: Optional[float] = None
    mean_case_delta_ci_high: Optional[float] = None


class BenchmarkResult(BaseModel):
    run_summary: dict[str, BenchmarkStats]
    # Per-agent with_skill - without_skill deltas, keyed by agent value.
    deltas: dict[str, DeltaStats] = Field(default_factory=dict)
    # Kept for backward compatibility: equals the single agent's delta when
    # exactly one agent was run, otherwise None.
    delta: Optional[DeltaStats] = None
    # Phase 1 paired per-case reporting (additive; absent on old artifacts).
    paired: dict[str, PairedAgentStats] = Field(default_factory=dict)
    # Provenance (additive): backend, effective grader, judge/candidate
    # model overlap flag. None on legacy artifacts.
    backend: Optional[str] = None
    grader_model: Optional[str] = None
    judge_overlap: Optional[bool] = None


class DeltaStats(BaseModel):
    pass_rate: float
    time_seconds: float
    tokens: float
    # None when either side of the comparison had no usable cost.
    cost_usd: Optional[float] = None
