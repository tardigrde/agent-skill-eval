"""Re-grading CLI command (grade)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Optional

import typer
from rich.markup import escape as markup_escape

from agent_skill_eval.atomic import write_json_atomic
from agent_skill_eval.cli.app import app, console
from agent_skill_eval.cli.common import (
    _grader_settings,
)
from agent_skill_eval.fixtures import build_fixture_file_map
from agent_skill_eval.graders import (
    GRADER_API_CHAT_COMPLETIONS,
    GRADER_APIS,
    LLMGrader,
    assertion_text,
    classify_assertion,
    grade_assertions,
    resolve_assertion_id,
    summarize_assertion_results,
)
from agent_skill_eval.models import (
    AgentType,
    AssertionResult,
    BudgetConfig,
    EvalCase,
    GitStateSnapshot,
    GradingResult,
    SideEffectContract,
    TimingData,
)
from agent_skill_eval.reports import _collect_results, _eval_id_for_dir
from agent_skill_eval.runner import apply_side_effect_contract, compute_benchmark, eval_case_hash
from agent_skill_eval.skills import SkillInstaller
from agent_skill_eval.snapshot import fixture_hashes as _fixture_hashes
from agent_skill_eval.snapshot import load_snapshot
from agent_skill_eval.summary import leaf_config_dirs as _leaf_config_dirs


def _get_llm_grader_cls() -> Any:
    pkg = sys.modules.get("agent_skill_eval.cli")
    if pkg is not None and hasattr(pkg, "LLMGrader"):
        return pkg.LLMGrader
    return LLMGrader


@app.command()
def grade(
    workspace: Path = typer.Option(..., "--workspace", "-w", help="Path to iteration workspace"),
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
    grader_openwebui: bool = typer.Option(
        False,
        "--grader-openwebui",
        help="Use the DT OpenWebUI grader endpoint; only allows Gemini 3.1 Flash Lite",
    ),
    allow_insecure_base_url: bool = typer.Option(
        False,
        "--allow-insecure-base-url",
        help="Allow http (non-loopback) grader base URLs that carry credentials",
    ),
    recompute_benchmark: bool = typer.Option(
        False, "--recompute-benchmark", help="Recompute benchmark.json from updated grading.json files"
    ),
    skill: Optional[Path] = typer.Option(
        None,
        "--skill",
        "-s",
        help="Optional skill directory; warns when its hash differs from the snapshot fingerprint",
    ),
    evals: Optional[Path] = typer.Option(
        None,
        "--evals",
        "-e",
        help="Optional evals.json; warns when a case/fixture fingerprint differs from the snapshot",
    ),
):
    """Re-grade existing eval results using saved eval metadata and state snapshots."""
    if not workspace.exists():
        console.print(f"[red]Workspace not found: {workspace}[/red]")
        raise typer.Exit(1)

    console.print(f"[yellow]Re-grading results in {workspace}...[/yellow]")
    console.print(
        "[yellow]Note: LLM-graded assertions are re-evaluated from scratch; "
        "their verdicts may differ from the original run.[/yellow]"
    )

    meta_path = workspace / "evals_meta.json"
    if not meta_path.exists():
        console.print(
            f"[red]No evals_meta.json in {workspace}. Cannot determine assertions. "
            f"Re-run 'agent-skill-eval run' to generate it.[/red]"
        )
        raise typer.Exit(1)

    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)

    eval_lookup: dict[str, dict] = {}
    for eval_case in meta.get("evals", []):
        eval_lookup[str(eval_case["id"])] = eval_case

    if not isinstance(grader_api, str):
        # No explicit flag: reuse the artifact's recorded shape. Artifacts
        # from before the field existed were always graded over Chat
        # Completions, so default to that instead of env inference.
        recorded_api = (meta.get("grader") or {}).get("api")
        grader_api = recorded_api if recorded_api in GRADER_APIS else GRADER_API_CHAT_COMPLETIONS

    # Recorded effective grader (Phase 2): absent flags reuse the grader
    # the original run actually used, instead of today's defaults/env.
    recorded_grader = meta.get("grader") or {}
    if not isinstance(grader_model, str) and isinstance(recorded_grader.get("model"), str):
        grader_model = recorded_grader["model"]
    if not isinstance(grader_base_url, str) and isinstance(recorded_grader.get("base_url"), str):
        grader_base_url = recorded_grader["base_url"]
    if not isinstance(grader_key_file, (str, Path)) and recorded_grader.get("key_file"):
        recorded_key = Path(str(recorded_grader["key_file"]))
        if recorded_key.is_file():
            grader_key_file = recorded_key
        else:
            console.print(
                f"[yellow]Warning: recorded grader key file {recorded_key} is not readable here; "
                "falling back to environment keys.[/yellow]"
            )
    suite_meta = meta
    last_run_backend: str | None = None

    grader = _grader_settings(
        grader_model=grader_model,
        grader_base_url=grader_base_url,
        grader_key_file=grader_key_file,
        grader_openwebui=grader_openwebui,
        grader_api=grader_api,
        allow_insecure_base_url=allow_insecure_base_url,
    )
    try:
        llm_grader = (
            _get_llm_grader_cls()(
                model=grader["model"],
                base_url=grader["base_url"],
                api_key_file=grader["key_file"],
                allowed_models=grader["allowed_models"],
                api=grader["api"],
                allow_insecure_base_url=grader["allow_insecure_base_url"],
            )
            if grader["model"]
            else None
        )
    except Exception:
        llm_grader = None

    # Optional fingerprint inputs (Phase 2): only consulted when the user
    # explicitly passes --skill/--evals; never ambient re-hashing.
    expected_skill_hash: str | None = None
    if isinstance(skill, Path):
        try:
            expected_skill_hash = SkillInstaller(skill).content_hash()
        except (OSError, ValueError) as e:
            console.print(f"[yellow]Warning: could not hash --skill {skill}: {e}[/yellow]")
    expected_case_fingerprints: dict[str, tuple[str, dict[str, str]]] = {}
    if isinstance(evals, Path):
        try:
            provided = json.loads(evals.read_text(encoding="utf-8"))
            for case_data in provided.get("evals", []):
                try:
                    case_obj = EvalCase(**case_data)
                    combined: dict[str, Path] = {}
                    combined.update(build_fixture_file_map(evals.parent, list(case_obj.files)))
                    combined.update(build_fixture_file_map(evals.parent, list(case_obj.uncommitted_files)))
                    expected_case_fingerprints[str(case_obj.id)] = (
                        eval_case_hash(case_obj),
                        _fixture_hashes(combined),
                    )
                except (OSError, ValueError, json.JSONDecodeError) as e:
                    console.print(f"[yellow]Warning: could not fingerprint one eval case: {e}[/yellow]")
                    continue
        except (OSError, ValueError, json.JSONDecodeError) as e:
            console.print(f"[yellow]Warning: could not fingerprint --evals {evals}: {e}[/yellow]")

    def _fingerprint_warnings(snapshot_manifest: dict, case_id: str) -> list[str]:
        warnings: list[str] = []
        if expected_skill_hash and snapshot_manifest.get("skill_hash") != expected_skill_hash:
            warnings.append(f"skill hash mismatch (snapshot {str(snapshot_manifest.get('skill_hash'))[:12]}...)")
        expected = expected_case_fingerprints.get(case_id)
        if expected:
            expected_hash, expected_fixtures = expected
            if snapshot_manifest.get("eval_case_hash") != expected_hash:
                warnings.append("eval case hash mismatch")
            recorded_fixtures = snapshot_manifest.get("fixture_hashes") or {}
            expected_keys = set(expected_fixtures)
            recorded_keys = set(recorded_fixtures)
            if recorded_keys != expected_keys:
                added = sorted(expected_keys - recorded_keys)
                removed = sorted(recorded_keys - expected_keys)
                warnings.append(f"fixture set differs (added since run: {added}; removed since run: {removed})")
            else:
                for rel, digest in expected_fixtures.items():
                    if recorded_fixtures[rel] != digest:
                        warnings.append(f"fixture {rel!r} hash mismatch")
                        break
        return warnings

    # Recorded budget for synthetic budget verdicts (from summary.json).
    recorded_budget: BudgetConfig | None = None
    summary_path = workspace / "summary.json"
    if summary_path.exists():
        try:
            budget_data = json.loads(summary_path.read_text(encoding="utf-8")).get("budget") or {}
            budget_fields = {
                field: budget_data.get(field)
                for field in (
                    "max_input_tokens",
                    "max_non_cached_input_tokens",
                    "max_output_tokens",
                    "max_reasoning_tokens",
                    "max_total_tokens",
                    "max_cost_usd",
                    "max_duration_seconds",
                    "action",
                )
                if budget_data.get(field) is not None
            }
            if budget_fields:
                recorded_budget = BudgetConfig.model_validate(budget_fields)
        except (OSError, json.JSONDecodeError, ValueError):
            recorded_budget = None

    fingerprint_warned_cases: set[str] = set()
    updated = 0
    for eval_dir in sorted(workspace.glob("eval-*")):
        eval_id = _eval_id_for_dir(eval_dir)
        eval_case = eval_lookup.get(eval_id)
        if not eval_case:
            console.print(f"  [yellow]No metadata for {eval_dir.name}, skipping[/yellow]")
            continue

        assertions = eval_case.get("assertions", [])
        should_trigger = eval_case.get("should_trigger", True)

        for agent_dir in sorted(eval_dir.iterdir()):
            if not agent_dir.is_dir():
                continue
            for config_dir in _leaf_config_dirs(agent_dir):
                output_path = config_dir / "outputs" / "output.txt"
                if not output_path.exists():
                    continue

                workspace_path = None
                run_backend = None
                meta_path = config_dir / "run_meta.json"
                if meta_path.exists():
                    try:
                        run_meta_data = json.loads(meta_path.read_text(encoding="utf-8"))
                        run_backend = run_meta_data.get("backend") or suite_meta.get("backend")
                        last_run_backend = run_backend
                        candidate = run_meta_data.get("workspace_path")
                        if candidate and Path(candidate).is_dir():
                            workspace_path = Path(candidate)
                    except (OSError, json.JSONDecodeError):
                        workspace_path = None

                grading_path = config_dir / "grading.json"
                original_data = None
                if grading_path.exists():
                    original_path = config_dir / "grading.original.json"
                    try:
                        original_data = json.loads(grading_path.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError):
                        original_data = None
                        # Preserve even a corrupt original byte-for-byte.
                        if not original_path.exists():
                            try:
                                original_path.write_bytes(grading_path.read_bytes())
                            except OSError:
                                pass
                    if original_data is not None and not original_path.exists():
                        original_path.write_text(json.dumps(original_data, indent=2), encoding="utf-8")
                # Diff baseline is the preserved original when present.
                diff_baseline = original_data
                preserved_original = config_dir / "grading.original.json"
                if preserved_original.exists():
                    try:
                        diff_baseline = json.loads(preserved_original.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError):
                        pass

                snapshot = load_snapshot(config_dir)
                if snapshot is not None and eval_id not in fingerprint_warned_cases:
                    fingerprint_warned_cases.add(eval_id)
                    for warning in _fingerprint_warnings(snapshot["manifest"], eval_id):
                        console.print(f"  [yellow]Fingerprint warning ({eval_id}): {warning}[/yellow]")

                def _load_recorded_state(name: str, _config_dir: Path = config_dir) -> GitStateSnapshot | None:
                    state_path = _config_dir / "outputs" / name
                    if not state_path.exists():
                        return None
                    try:
                        return GitStateSnapshot(**json.loads(state_path.read_text(encoding="utf-8")))
                    except (OSError, json.JSONDecodeError, ValueError):
                        return None

                pre_state = _load_recorded_state("pre_state.json")
                post_state = _load_recorded_state("post_state.json")

                agent_output = output_path.read_text()
                judge_context_path = config_dir / "outputs" / "judge_context.json"
                persisted_judge_context: dict | None = None
                if judge_context_path.exists():
                    try:
                        loaded_ctx = json.loads(judge_context_path.read_text(encoding="utf-8"))
                        if isinstance(loaded_ctx, dict):
                            persisted_judge_context = loaded_ctx
                    except (OSError, json.JSONDecodeError):
                        persisted_judge_context = None

                # Harbor iterations preserve ALL recorded non-LLM verdicts
                # (verifier, host-remote, side-effect-contract, budget, hook)
                # keyed by stable assertion_id (falling back to text for v1),
                # and only re-grade LLM-routed assertions using judge_context.json.
                if run_backend == "harbor" and original_data:
                    recorded_by_id: dict[str, dict] = {}
                    recorded_by_text: dict[str, dict] = {}
                    for r in original_data.get("assertion_results", []):
                        if r.get("method") == "llm":
                            continue
                        if r.get("assertion_id"):
                            recorded_by_id[str(r["assertion_id"])] = r
                        if r.get("text"):
                            recorded_by_text.setdefault(str(r["text"]), r)

                    if persisted_judge_context is None and snapshot is None and workspace_path is None:
                        console.print(
                            f"  [yellow]Warning: no judge_context.json or workspace for Harbor run "
                            f"{config_dir.name}; LLM re-grading runs in degraded mode.[/yellow]"
                        )

                    preserved: list[AssertionResult] = []
                    llm_positions: list[tuple[int, str, str]] = []
                    for idx, spec in enumerate(assertions):
                        aid = resolve_assertion_id(spec, idx)
                        text = assertion_text(spec)
                        original = recorded_by_id.get(aid) or recorded_by_text.get(text)
                        if original is not None:
                            try:
                                carried = AssertionResult(
                                    **{**original, "assertion_id": aid, "evidence_source": "carried"}
                                )
                                preserved.append(carried)
                                continue
                            except (TypeError, ValueError):
                                pass
                        if classify_assertion(spec) == "llm":
                            llm_positions.append((len(preserved), aid, text))
                            preserved.append(
                                AssertionResult(
                                    assertion_id=aid,
                                    text=text,
                                    passed=False,
                                    evidence=(
                                        "Not deterministically checkable and no LLM grader configured "
                                        "(set OPENROUTER_API_KEY, OPENAI_API_KEY, or pass a grader key file); "
                                        "assertion skipped"
                                    ),
                                    method="skipped",
                                    skipped=True,
                                    evidence_source="log",
                                )
                            )
                        else:
                            # Fallback when original Harbor verdict was missing for this assertion
                            single = grade_assertions(
                                [spec],
                                agent_output,
                                config_dir / "outputs",
                                eval_case.get("expected_output", ""),
                                llm_grader,
                                workspace=None if snapshot is not None else workspace_path,
                                pre_state=pre_state,
                                post_state=post_state,
                                should_trigger=should_trigger,
                                snapshot=snapshot,
                                judge_context=persisted_judge_context,
                            )
                            res = single.assertion_results[0]
                            res.assertion_id = aid
                            preserved.append(res)

                    if llm_positions and llm_grader is not None:
                        llm_results = llm_grader.grade(
                            [text for _, _, text in llm_positions],
                            agent_output,
                            config_dir / "outputs",
                            eval_case.get("expected_output", ""),
                            workspace=None if snapshot is not None else workspace_path,
                            snapshot=snapshot,
                            assertion_ids=[aid for _, aid, _ in llm_positions],
                            judge_context=persisted_judge_context,
                        )
                        by_id = {r.assertion_id: r for r in llm_results if r.assertion_id}
                        for pos, aid, _text in llm_positions:
                            if aid in by_id:
                                preserved[pos] = by_id[aid]

                    grading = GradingResult(
                        assertion_results=preserved,
                        summary=summarize_assertion_results(preserved),
                    )
                else:
                    grading = grade_assertions(
                        assertions,
                        agent_output,
                        config_dir / "outputs",
                        eval_case.get("expected_output", ""),
                        llm_grader,
                        workspace=None if snapshot is not None else workspace_path,
                        pre_state=pre_state,
                        post_state=post_state,
                        should_trigger=should_trigger,
                        snapshot=snapshot,
                        judge_context=persisted_judge_context,
                    )

                # Synthetic verdicts recomputed from recorded data:
                # side-effect contract from pre/post states, budget from
                # timing.json + the recorded budget config.
                contract_data = eval_case.get("side_effect_contract")
                if contract_data and pre_state is not None and post_state is not None:
                    try:
                        contract = SideEffectContract(**contract_data)
                    except ValueError:
                        contract = None
                    if contract is not None and not any(
                        r.method == "side-effect-contract" for r in grading.assertion_results
                    ):
                        grading = apply_side_effect_contract(grading, contract, pre_state, post_state)
                        for result in grading.assertion_results:
                            if result.method == "side-effect-contract":
                                result.evidence_source = "git-state"
                if recorded_budget is not None and recorded_budget.enabled:
                    timing_path = config_dir / "timing.json"
                    if timing_path.exists():
                        try:
                            timing_obj = TimingData(**json.loads(timing_path.read_text(encoding="utf-8")))
                        except (OSError, json.JSONDecodeError, ValueError):
                            timing_obj = None
                        if timing_obj is not None:
                            violations = recorded_budget.violations(timing_obj)
                            if (
                                violations
                                and recorded_budget.action != "warn"
                                and not any(r.method == "budget" for r in grading.assertion_results)
                            ):
                                budget_result = AssertionResult(
                                    text="The run stayed within its budget",
                                    passed=False,
                                    evidence="budget exceeded: " + "; ".join(violations),
                                    method="budget",
                                    evidence_source="log",
                                )
                                all_results = [*grading.assertion_results, budget_result]
                                grading = GradingResult(
                                    assertion_results=all_results,
                                    summary=summarize_assertion_results(all_results),
                                )

                # Synthetic verdicts that could not be recomputed (e.g.
                # Harbor contract verdicts with no recorded state files)
                # are carried from the original grading rather than dropped.
                if original_data:
                    seen_synthetic = {(r.method, r.text) for r in grading.assertion_results}
                    carried_synthetics = list(grading.assertion_results)
                    for original in original_data.get("assertion_results", []):
                        if original.get("method") not in {"side-effect-contract", "budget"}:
                            continue
                        key = (str(original.get("method")), str(original.get("text")))
                        if key in seen_synthetic:
                            continue
                        seen_synthetic.add(key)
                        try:
                            carried_synthetics.append(AssertionResult(**{**original, "evidence_source": "carried"}))
                        except (TypeError, ValueError):
                            continue
                    if len(carried_synthetics) != len(grading.assertion_results):
                        grading = GradingResult(
                            assertion_results=carried_synthetics,
                            summary=summarize_assertion_results(carried_synthetics),
                        )

                # Hook verdicts are carried forward, tagged, never re-run
                # or invented (dedupe by method+text).
                if original_data:
                    seen = {(r.method, r.text) for r in grading.assertion_results}
                    carried_results = list(grading.assertion_results)
                    for original in original_data.get("assertion_results", []):
                        if original.get("method") != "hook":
                            continue
                        key = (str(original.get("method")), str(original.get("text")))
                        if key in seen:
                            continue
                        seen.add(key)
                        try:
                            carried_results.append(AssertionResult(**{**original, "evidence_source": "carried"}))
                        except (TypeError, ValueError):
                            continue
                    if len(carried_results) != len(grading.assertion_results):
                        grading = GradingResult(
                            assertion_results=carried_results,
                            summary=summarize_assertion_results(carried_results),
                        )

                if diff_baseline:

                    def _status_of(entry: dict) -> str:
                        if entry.get("skipped"):
                            return "skipped"
                        return "passed" if entry.get("passed") else "failed"

                    def _result_status(result: AssertionResult) -> str:
                        if result.skipped:
                            return "skipped"
                        return "passed" if result.passed else "failed"

                    original_by_key = {
                        (str(r.get("method")), str(r.get("text"))): _status_of(r)
                        for r in diff_baseline.get("assertion_results", [])
                    }
                    for result in grading.assertion_results:
                        key = (result.method, result.text)
                        if key in original_by_key and original_by_key[key] != _result_status(result):
                            console.print(
                                f"    [yellow]changed: {markup_escape(result.text)!r} "
                                f"{original_by_key[key]} -> {_result_status(result)} "
                                f"({result.evidence_source})[/yellow]"
                            )

                write_json_atomic(grading_path, grading.model_dump())

                console.print(
                    f"  {eval_dir.name}/{agent_dir.name}/{config_dir.relative_to(agent_dir)}: "
                    f"{grading.summary.passed}/{grading.summary.total} passed"
                )
                updated += 1

    if recompute_benchmark:
        results = _collect_results(workspace)
        agents = sorted(
            {str(r.get("agent")) for r in results.values() if r.get("agent") and r.get("agent") != "unknown"}
        )
        agent_types = [AgentType(a) for a in agents if a in {t.value for t in AgentType}]
        recorded_models = {
            r.get("agent"): r.get("model") for r in results.values() if r.get("agent") and r.get("model")
        }
        benchmark = compute_benchmark(
            results,
            agent_types,
            with_baseline=any(not r.get("with_skill", True) for r in results.values()),
            grader_model=grader["model"] or None,
            backend=(suite_meta.get("backend") if isinstance(suite_meta.get("backend"), str) else last_run_backend),
            agent_models=recorded_models or None,
        )
        write_json_atomic(workspace / "benchmark.json", benchmark.model_dump())
        console.print("[green]benchmark.json recomputed[/green]")
    else:
        console.print("[yellow]benchmark.json NOT recomputed. Re-run 'ase run' or pass --recompute-benchmark.[/yellow]")

    console.print(f"[green]Re-grading complete! Updated {updated} grading file(s).[/green]")
