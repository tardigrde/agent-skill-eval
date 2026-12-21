"""Harbor container ExecutionBackend wrapping harbor.run."""

from __future__ import annotations

from agent_skill_eval.backends.protocol import BackendCapabilities, RunRequest, RunResult
from agent_skill_eval.harbor.run import HARBOR_AGENTS, HarborRunOptions, run_harbor
from agent_skill_eval.models import AgentType


class HarborBackend:
    """Execute agents inside Docker-isolated Harbor environments."""

    capabilities = BackendCapabilities(
        name="harbor",
        isolated=True,
        supports_resume=False,
        supports_fake_agent=False,
        supports_host_exec=True,
        supports_live_remote=True,
        supports_parallel_arms=True,
    )

    def validate_request(self, request: RunRequest) -> list[str]:
        errors: list[str] = []
        if not request.agents:
            errors.append("At least one agent must be specified.")
        if request.resume and not self.capabilities.supports_resume:
            errors.append("The Harbor backend does not support --resume; use --force or a new --iteration.")
        if request.codex_sandbox and request.codex_sandbox != "workspace-write":
            errors.append(
                f"--codex-sandbox={request.codex_sandbox!r} is not supported on the Harbor backend; "
                "container isolation already sandboxes the agent."
            )
        for agent in request.agents:
            if agent == AgentType.FAKE and not self.capabilities.supports_fake_agent:
                errors.append("The Harbor backend does not support the 'fake' agent; use --backend native.")
            elif agent not in HARBOR_AGENTS:
                errors.append(f"Agent {agent.value!r} is not supported on the Harbor backend.")
        missing_models = [agent.value for agent in request.agents if not request.agent_models.get(agent)]
        if missing_models:
            flags = ", ".join(f"--agent-model {name}=<provider/model>" for name in missing_models)
            errors.append(f"The Harbor backend needs an explicit model for each agent: {flags}")
        return errors

    def run(self, request: RunRequest) -> RunResult:
        errors = self.validate_request(request)
        if errors:
            raise ValueError("; ".join(errors))

        options = HarborRunOptions(
            evals_path=request.evals_path,
            skill_path=request.skill_path,
            workspace=request.workspace_base,
            iteration=request.iteration,
            agents=list(request.agents),
            agent_models=dict(request.agent_models),
            runs=request.runs,
            concurrency=request.concurrency,
            with_baseline=request.with_baseline,
            grader_model=request.grader_model,
            grader_base_url=request.grader_base_url,
            grader_key_file=request.grader_key_file,
            grader_api_key=request.grader_api_key,
            grader_api_key_env=request.grader_api_key_env,
            grader_allowed_models=request.grader_allowed_models,
            eval_ids=list(request.eval_ids),
            side_effect_levels=list(request.side_effect_levels),
            base_image=request.base_image,
            workdir=request.workdir,
            task_version=request.task_version,
            harbor_bin=request.harbor_bin,
            jobs_dir=request.jobs_dir,
            reasoning_effort=request.reasoning_effort,
            agent_base_url=request.harness_base_url,
            agent_api_key_name=request.agent_api_key_name,
            agent_timeout=request.agent_timeout,
            agent_retries=request.agent_max_retries,
            pre_run_commands=list(request.pre_run_commands),
            post_grade_commands=list(request.post_grade_commands),
            post_run_commands=list(request.post_run_commands),
            budget=request.budget,
            pricing=dict(request.pricing),
            source_repo=request.source_repo,
            grader_api=request.grader_api,
            grader_concurrency=request.grader_concurrency,
            use_image_cache=request.use_image_cache,
            allow_external_skill_links=request.allow_external_skill_links,
            allow_insecure_base_url=request.allow_insecure_base_url,
            force=request.force,
        )
        iteration_dir = run_harbor(options)
        return RunResult(iteration_dir=iteration_dir, backend=self.capabilities.name)
