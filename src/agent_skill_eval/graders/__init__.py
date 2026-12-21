"""Graders package: deterministic assertions, LLM judge, and grading orchestration."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from agent_skill_eval.graders.deterministic import (
    DeterministicGrader,
    _fetch_pr_for_branch,
    _is_open_pr_state,
)
from agent_skill_eval.graders.llm_judge import (
    _JUDGE_EXCLUDED_DIRS,
    _RESPONSES_ENV_API_KEYS,
    DEFAULT_GRADER_BASE_URL,
    DEFAULT_GRADER_MAX_RETRIES,
    DEFAULT_GRADER_MODEL,
    DEFAULT_GRADER_TIMEOUT,
    GRADER_API_CHAT_COMPLETIONS,
    GRADER_API_RESPONSES,
    GRADER_APIS,
    JUDGE_MAX_OUTPUT_TOKENS,
    OPENWEBUI_GRADER_BASE_URL,
    OPENWEBUI_GRADER_MODEL,
    OPENWEBUI_GRADER_MODELS,
    BadRequestError,
    LLMGrader,
    OpenAI,
    OpenAIError,
    _effective_grader_base_url,
    _extract_json_text,
    _grader_api_key_env_names,
    _is_loopback_host,
    _is_responses_vendor_base,
    _resolve_grader_timeout,
    _responses_env_base_url,
    _scrub_secret_values,
    _snapshot_context_to_listing_and_contents,
    _split_grader_base_url,
    _truncate_head_tail,
    _validate_grader_api,
    build_judge_context,
    console,
    resolve_grader_api,
    validate_base_url,
)
from agent_skill_eval.graders.registry import (
    _coerce_structured_assertion,
    _load_state,
    _normalize_assertion_text,
    _resolve_workspace_path,
    _snapshot_evidence_source,
    assertion_text,
    classify_assertion,
    resolve_assertion_id,
    summarize_assertion_results,
)
from agent_skill_eval.models import (
    AssertionResult,
    AssertionSpec,
    GitStateSnapshot,
    GradingResult,
)


def grade_assertions(
    assertions: list[AssertionSpec],
    agent_output: str,
    output_dir: Path,
    expected_output: str,
    llm_grader: LLMGrader | None = None,
    workspace: Path | None = None,
    pre_state: GitStateSnapshot | None = None,
    post_state: GitStateSnapshot | None = None,
    should_trigger: bool = True,
    snapshot: dict | None = None,
    *,
    allow_host_exec: bool = False,
    verifier_files_dir: Path | None = None,
    judge_context: dict[str, Any] | None = None,
) -> GradingResult:
    det_grader = DeterministicGrader(
        pre_state=pre_state,
        post_state=post_state,
        snapshot=snapshot,
        allow_host_exec=allow_host_exec,
        verifier_files_dir=verifier_files_dir,
    )
    det_results = det_grader.grade(
        assertions, output_dir, agent_output, workspace=workspace, should_trigger=should_trigger
    )

    undetermined_entries = [
        (idx, r) for idx, r in enumerate(det_results) if "Could not deterministically check" in r.evidence
    ]

    if undetermined_entries and llm_grader:
        undetermined_texts = [r.text for _, r in undetermined_entries]
        undetermined_ids = [r.assertion_id or f"a{idx}" for idx, r in undetermined_entries]
        llm_results = llm_grader.grade(
            undetermined_texts,
            agent_output,
            output_dir,
            expected_output,
            workspace=workspace,
            snapshot=snapshot,
            assertion_ids=undetermined_ids,
            judge_context=judge_context,
        )
        if snapshot is not None:
            for result in llm_results:
                result.evidence_source = "log" if result.skipped else "snapshot"
        by_id = {r.assertion_id: r for r in llm_results if r.assertion_id}
        all_results = list(det_results)
        for (idx, det_res), aid in zip(undetermined_entries, undetermined_ids, strict=True):
            replacement = by_id.get(aid)
            if replacement is None:
                replacement = next(
                    (
                        r
                        for r in llm_results
                        if _normalize_assertion_text(r.text) == _normalize_assertion_text(det_res.text)
                    ),
                    None,
                )
            if replacement is not None:
                replacement.assertion_id = aid
                all_results[idx] = replacement
    elif undetermined_entries:
        # No LLM grader available: skip these assertions instead of failing
        # them, so a missing API key doesn't masquerade as agent failure.
        all_results = list(det_results)
        for idx, r in undetermined_entries:
            all_results[idx] = AssertionResult(
                assertion_id=r.assertion_id or f"a{idx}",
                text=r.text,
                passed=False,
                evidence=(
                    "Not deterministically checkable and no LLM grader configured "
                    "(set OPENROUTER_API_KEY, OPENAI_API_KEY, or pass a grader key file); assertion skipped"
                ),
                method="skipped",
                skipped=True,
                evidence_source=("snapshot" if snapshot is not None else "live"),
            )
    else:
        all_results = det_results

    return GradingResult(
        assertion_results=all_results,
        summary=summarize_assertion_results(all_results),
    )


__all__ = [
    "BadRequestError",
    "DEFAULT_GRADER_BASE_URL",
    "DEFAULT_GRADER_MAX_RETRIES",
    "DEFAULT_GRADER_MODEL",
    "DEFAULT_GRADER_TIMEOUT",
    "DeterministicGrader",
    "GRADER_API_CHAT_COMPLETIONS",
    "GRADER_API_RESPONSES",
    "GRADER_APIS",
    "JUDGE_MAX_OUTPUT_TOKENS",
    "LLMGrader",
    "OPENWEBUI_GRADER_BASE_URL",
    "OPENWEBUI_GRADER_MODEL",
    "OPENWEBUI_GRADER_MODELS",
    "OpenAI",
    "OpenAIError",
    "_JUDGE_EXCLUDED_DIRS",
    "_RESPONSES_ENV_API_KEYS",
    "_coerce_structured_assertion",
    "_effective_grader_base_url",
    "_extract_json_text",
    "_fetch_pr_for_branch",
    "_grader_api_key_env_names",
    "_is_loopback_host",
    "_is_open_pr_state",
    "_is_responses_vendor_base",
    "_load_state",
    "_normalize_assertion_text",
    "_resolve_grader_timeout",
    "_resolve_workspace_path",
    "_responses_env_base_url",
    "_scrub_secret_values",
    "_snapshot_context_to_listing_and_contents",
    "_snapshot_evidence_source",
    "_split_grader_base_url",
    "_truncate_head_tail",
    "_validate_grader_api",
    "assertion_text",
    "build_judge_context",
    "classify_assertion",
    "console",
    "grade_assertions",
    "resolve_assertion_id",
    "resolve_grader_api",
    "summarize_assertion_results",
    "validate_base_url",
]
