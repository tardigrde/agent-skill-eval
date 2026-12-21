"""Native host ExecutionBackend wrapping EvalRunner."""

from __future__ import annotations

from agent_skill_eval.backends.protocol import BackendCapabilities, RunRequest, RunResult
from agent_skill_eval.runner import EvalRunner


class NativeBackend:
    """Execute agents directly on the local host via EvalRunner."""

    capabilities = BackendCapabilities(
        name="native",
        isolated=False,
        supports_resume=True,
        supports_fake_agent=True,
        supports_host_exec=True,
        supports_live_remote=True,
        supports_parallel_arms=True,
    )

    def validate_request(self, request: RunRequest) -> list[str]:
        errors: list[str] = []
        if not request.agents:
            errors.append("At least one agent must be specified.")
        if request.concurrency < 1:
            errors.append("concurrency must be >= 1.")
        if request.runs < 1:
            errors.append("runs must be >= 1.")
        return errors

    def run(self, request: RunRequest) -> RunResult:
        errors = self.validate_request(request)
        if errors:
            raise ValueError("; ".join(errors))

        agent_models = {agent: model for agent, model in request.agent_models.items() if model}
        runner = EvalRunner(
            skill_path=request.skill_path,
            evals_path=request.evals_path,
            workspace_base=request.workspace_base,
            agents=list(request.agents),
            concurrency=request.concurrency,
            with_baseline=request.with_baseline,
            grader_model=request.grader_model,
            grader_base_url=request.grader_base_url,
            grader_key_file=request.grader_key_file,
            grader_api_key=request.grader_api_key,
            grader_api_key_env=request.grader_api_key_env,
            grader_allowed_models=request.grader_allowed_models,
            grader_api=request.grader_api,
            agent_models=agent_models,
            source_repo=request.source_repo,
            harness_base_url=request.harness_base_url,
            agent_timeout=request.agent_timeout,
            agent_max_retries=request.agent_max_retries,
            runs=request.runs,
            eval_ids=list(request.eval_ids),
            side_effect_levels=list(request.side_effect_levels),
            budget=request.budget,
            pricing=dict(request.pricing),
            pre_run_commands=list(request.pre_run_commands),
            post_grade_commands=list(request.post_grade_commands),
            post_run_commands=list(request.post_run_commands),
            reasoning_effort=request.reasoning_effort,
            codex_sandbox=request.codex_sandbox,
            allow_external_skill_links=request.allow_external_skill_links,
            allow_insecure_base_url=request.allow_insecure_base_url,
            allow_host_exec=request.allow_host_exec,
            regrade_snapshot=request.regrade_snapshot,
            keep_workspace=request.keep_workspace,
            resume=request.resume,
            force=request.force,
        )
        iteration_dir = runner.run(request.iteration)
        return RunResult(iteration_dir=iteration_dir, backend=self.capabilities.name)
