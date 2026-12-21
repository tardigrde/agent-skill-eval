"""M1 correctness and verifier-trust regression tests."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from agent_skill_eval.cli import app
from agent_skill_eval.git_state import capture_git_state
from agent_skill_eval.graders import (
    DeterministicGrader,
    LLMGrader,
    build_judge_context,
)
from agent_skill_eval.harbor.baseline import baseline_violations, build_baseline
from agent_skill_eval.harbor.export import export_suite
from agent_skill_eval.harbor.importer import import_job
from agent_skill_eval.harbor.models import HarborBaseline, HarborCase, HarborExportManifest
from agent_skill_eval.harbor.remote import check_no_pr_created, check_no_push
from agent_skill_eval.harbor.verifier import grade as verify_grade
from agent_skill_eval.harnesses import ClaudeCodeHarness, detect_skill_invocation
from agent_skill_eval.models import (
    AgentType,
    AssertionResult,
    GradingResult,
    RunMeta,
    StructuredAssertion,
    TimingData,
    parse_versioned_artifact,
)
from agent_skill_eval.runner import EvalRunner
from agent_skill_eval.validation import EvalSuiteValidationError, load_and_validate_suite


def _init_git_repo(repo: Path) -> None:
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=repo, check=True, timeout=30)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True, timeout=30)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True, timeout=30)


def _commit_all(repo: Path, msg: str) -> str:
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True, timeout=30)
    subprocess.run(["git", "commit", "-q", "--allow-empty", "-m", msg], cwd=repo, check=True, timeout=30)
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True, timeout=30
    ).stdout.strip()


class TestM1VersionedArtifacts:
    def test_parse_v1_and_v2_timing_preserves_unknown_as_none(self):
        v1_payload = {
            "total_tokens": 120,
            "input_tokens": 100,
            "output_tokens": 20,
            "duration_ms": 500,
            "exit_code": 0,
        }
        v1 = parse_versioned_artifact(TimingData, v1_payload)
        assert v1.schema_version == 1
        assert v1.uncached_input_tokens is None
        assert v1.cached_input_tokens is None
        assert v1.cache_write_tokens is None
        assert v1.reasoning_tokens is None

        v2 = TimingData(
            total_tokens=150,
            input_tokens=100,
            uncached_input_tokens=60,
            cached_input_tokens=40,
            cache_write_tokens=10,
            output_tokens=50,
            reasoning_tokens=15,
            duration_ms=700,
        )
        assert v2.schema_version == 2
        reparsed = parse_versioned_artifact(TimingData, v2.model_dump())
        assert reparsed.schema_version == 2
        assert reparsed.uncached_input_tokens == 60
        assert reparsed.cached_input_tokens == 40
        assert reparsed.cache_write_tokens == 10
        assert reparsed.reasoning_tokens == 15

    def test_parse_v1_grading_and_run_meta(self):
        g = parse_versioned_artifact(
            GradingResult,
            {
                "assertion_results": [{"text": "ok", "passed": True, "evidence": "e"}],
                "summary": {"passed": 1, "failed": 0, "total": 1, "pass_rate": 1.0},
            },
        )
        assert g.schema_version == 1
        assert g.assertion_results[0].assertion_id is None

        meta = parse_versioned_artifact(
            RunMeta,
            {"eval_id": "e1", "agent": "fake", "with_skill": True, "iteration": 1},
        )
        assert meta.schema_version == 1


class TestM1ValidationAndPromptContamination:
    def test_force_skill_invocation_rejects_contaminated_prompt(self, tmp_path):
        evals_json = tmp_path / "evals.json"
        evals_json.write_text(
            json.dumps(
                {
                    "skill_name": "demo-skill",
                    "evals": [
                        {
                            "id": "bad",
                            "prompt": "Use the $demo-skill skill to do the work.",
                            "expected_output": "Work completed.",
                            "force_skill_invocation": True,
                            "assertions": ["something"],
                        }
                    ],
                }
            )
        )
        with pytest.raises(EvalSuiteValidationError) as exc:
            load_and_validate_suite(evals_json)
        assert "force_skill_invocation" in str(exc.value)

    def test_stage_files_requires_uncommitted_files(self, tmp_path):
        evals_json = tmp_path / "evals.json"
        evals_json.write_text(
            json.dumps(
                {
                    "skill_name": "demo-skill",
                    "evals": [
                        {
                            "id": "bad-stage",
                            "prompt": "Commit staged changes.",
                            "expected_output": "Committed.",
                            "stage_files": True,
                            "assertions": ["something"],
                        }
                    ],
                }
            )
        )
        with pytest.raises(EvalSuiteValidationError) as exc:
            load_and_validate_suite(evals_json)
        assert "stage_files" in str(exc.value)


class TestM1DirtyWorkspaceNativeAndHarbor:
    def test_native_stage_files_stages_uncommitted_files_not_fixtures(self, tmp_path):
        skill_dir = tmp_path / "skill"
        evals_dir = skill_dir / "evals"
        fixtures_dir = evals_dir / "fixtures"
        fixtures_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text("---\nname: stage-test\ndescription: Test\n---\n# Test\n")
        (fixtures_dir / "base.txt").write_text("committed\n")
        (fixtures_dir / "dirty.txt").write_text("staged work\n")

        evals_json = evals_dir / "evals.json"
        evals_json.write_text(
            json.dumps(
                {
                    "skill_name": "stage-test",
                    "evals": [
                        {
                            "id": "stage-case",
                            "prompt": "Inspect the staged file.",
                            "expected_output": "Inspected.",
                            "files": ["fixtures/base.txt"],
                            "uncommitted_files": ["fixtures/dirty.txt"],
                            "stage_files": True,
                            "assertions": [{"type": "file_exists", "path": "dirty.txt"}],
                        }
                    ],
                }
            )
        )

        out_dir = tmp_path / "out"
        runner = EvalRunner(
            skill_path=skill_dir,
            evals_path=evals_json,
            workspace_base=out_dir,
            agents=[AgentType.FAKE],
            with_baseline=False,
        )
        result_dir = runner.run(1)

        pre_state_path = result_dir / "eval-stage-case" / "fake" / "with_skill" / "outputs" / "pre_state.json"
        pre_state = json.loads(pre_state_path.read_text())
        assert any("dirty.txt" in line and line.startswith("A") for line in pre_state["status_porcelain"])

    def test_harbor_export_and_baseline_handle_uncommitted_and_staged_files(self, tmp_path):
        skill_dir = tmp_path / "skill"
        evals_dir = skill_dir / "evals"
        fixtures_dir = evals_dir / "fixtures"
        fixtures_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text("---\nname: dirty-skill\ndescription: Test\n---\n# Test\n")
        (fixtures_dir / "app.py").write_text("x = 1\n")
        (fixtures_dir / "pending.py").write_text("y = 2\n")

        evals_json = evals_dir / "evals.json"
        evals_json.write_text(
            json.dumps(
                {
                    "skill_name": "dirty-skill",
                    "evals": [
                        {
                            "id": "dirty-case",
                            "prompt": "Commit staged files.",
                            "expected_output": "Committed.",
                            "files": ["fixtures/app.py"],
                            "uncommitted_files": ["fixtures/pending.py"],
                            "stage_files": True,
                            "assertions": [{"type": "file_exists", "path": "pending.py"}],
                        }
                    ],
                }
            )
        )

        export_dir = tmp_path / "export"
        manifest = export_suite(evals_path=evals_json, skill_path=skill_dir, out_dir=export_dir)
        assert len(manifest.cases) == 1
        task_dir = export_dir / "tasks" / manifest.cases[0].task_names[0]
        dockerfile = (task_dir / "environment" / "Dockerfile").read_text()
        assert "COPY uncommitted/ /app/" in dockerfile
        assert "git -C /app add -A" in dockerfile
        assert (task_dir / "environment" / "uncommitted" / "fixtures" / "pending.py").is_file()

        baseline_data = json.loads((task_dir / "tests" / "baseline.json").read_text())
        assert [f["path"] for f in baseline_data["initial_worktree"]] == ["fixtures/pending.py"]
        assert baseline_data["initial_staged"] == ["fixtures/pending.py"]

        # Verify untouched uncommitted file produces zero baseline violations.
        repo = tmp_path / "work"
        repo.mkdir()
        _init_git_repo(repo)
        (repo / "app.py").write_text("x = 1\n")
        _commit_all(repo, "baseline")
        (repo / "pending.py").write_text("y = 2\n")
        baseline = build_baseline(
            {"app.py": fixtures_dir / "app.py"},
            uncommitted_map={"pending.py": fixtures_dir / "pending.py"},
            stage_files=True,
        )
        assert baseline_violations(repo, baseline) == []


class TestM1CommandPassesAndVerifierFiles:
    def test_verifier_files_hidden_from_harbor_agent_image_and_executed_in_verifier(self, tmp_path):
        skill_dir = tmp_path / "skill"
        evals_dir = skill_dir / "evals"
        fixtures_dir = evals_dir / "fixtures"
        hidden_dir = evals_dir / "hidden"
        fixtures_dir.mkdir(parents=True)
        hidden_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text("---\nname: calc-skill\ndescription: Calc\n---\n# Calc\n")
        (fixtures_dir / "calc.py").write_text("def add(a, b):\n    return a - b\n")
        (hidden_dir / "check_calc.py").write_text(
            "import sys\nfrom calc import add\nassert add(2, 3) == 5, 'wrong sum'\n"
        )

        evals_json = evals_dir / "evals.json"
        evals_json.write_text(
            json.dumps(
                {
                    "skill_name": "calc-skill",
                    "evals": [
                        {
                            "id": "fix-add",
                            "prompt": "Fix add() in calc.py.",
                            "expected_output": "Fixed add().",
                            "files": ["fixtures/calc.py"],
                            "verifier_files": ["hidden/check_calc.py"],
                            "assertions": [
                                {
                                    "id": "hidden-test",
                                    "type": "command_passes",
                                    "command": "PYTHONPATH=. python3 $ASE_VERIFIER_FILES/hidden/check_calc.py",
                                    "timeout": 15,
                                }
                            ],
                        }
                    ],
                }
            )
        )

        export_dir = tmp_path / "export"
        manifest = export_suite(evals_path=evals_json, skill_path=skill_dir, out_dir=export_dir)
        task_dir = export_dir / "tasks" / manifest.cases[0].task_names[0]
        # Hidden verifier files must NEVER be in environment/, ONLY in tests/verifier_files/.
        assert not (task_dir / "environment" / "fixtures" / "hidden" / "check_calc.py").exists()
        assert not (task_dir / "environment" / "verifier_files").exists()
        assert (task_dir / "tests" / "verifier_files" / "hidden" / "check_calc.py").is_file()

        case_payload = json.loads((task_dir / "tests" / "case.json").read_text())
        baseline_obj = HarborBaseline.model_validate_json((task_dir / "tests" / "baseline.json").read_text())

        # Run verify_grade on a broken workspace -> FAILS hidden command_passes test.
        broken_ws = tmp_path / "broken_ws"
        broken_ws.mkdir()
        _init_git_repo(broken_ws)
        (broken_ws / "calc.py").write_text("def add(a, b):\n    return a - b\n")
        sha = _commit_all(broken_ws, "baseline")
        (broken_ws / ".git" / "eval-baseline").write_text(sha + "\n")

        case_payload_ws = {**case_payload, "workdir": str(broken_ws)}
        with patch.dict(os.environ, {"HARBOR_TESTS_DIR": str(task_dir / "tests")}):
            res_broken, _ = verify_grade(case_payload_ws, baseline_obj)
        assert res_broken[0].assertion_id == "hidden-test"
        assert res_broken[0].passed is False

        # Fix calc.py -> PASSES hidden command_passes test.
        (broken_ws / "calc.py").write_text("def add(a, b):\n    return a + b\n")
        with patch.dict(os.environ, {"HARBOR_TESTS_DIR": str(task_dir / "tests")}):
            res_fixed, _ = verify_grade(case_payload_ws, baseline_obj)
        assert res_fixed[0].assertion_id == "hidden-test"
        assert res_fixed[0].passed is True

    def test_native_command_passes_requires_allow_host_exec(self, tmp_path):
        ws = tmp_path / "ws"
        ws.mkdir()
        vdir = tmp_path / "vfiles"
        vdir.mkdir()
        (vdir / "ok.py").write_text("print('ok')\n")
        assertion = StructuredAssertion(
            id="cmd1",
            type="command_passes",
            command="python3 $ASE_VERIFIER_FILES/ok.py",
            timeout=10,
        )

        g_denied = DeterministicGrader(allow_host_exec=False, verifier_files_dir=vdir)
        r_denied = g_denied.check_one(assertion, tmp_path, "", ws)
        assert r_denied.skipped is True
        assert r_denied.passed is False
        assert "--allow-host-exec" in r_denied.evidence

        g_allowed = DeterministicGrader(allow_host_exec=True, verifier_files_dir=vdir)
        r_allowed = g_allowed.check_one(assertion, tmp_path, "", ws)
        assert r_allowed.skipped is False
        assert r_allowed.passed is True


class TestM1ExplicitNegativeAssertions:
    def test_negative_git_assertions(self, tmp_path):
        repo = tmp_path / "repo"
        repo.mkdir()
        _init_git_repo(repo)
        (repo / "a.txt").write_text("v1\n")
        _commit_all(repo, "init")
        pre = capture_git_state(repo)
        post_same = capture_git_state(repo)

        g_same = DeterministicGrader(pre_state=pre, post_state=post_same)
        assert g_same.check_one(StructuredAssertion(type="no_new_branch"), tmp_path, "", repo).passed is True
        assert g_same.check_one(StructuredAssertion(type="no_new_commit"), tmp_path, "", repo).passed is True
        assert g_same.check_one(StructuredAssertion(type="no_push"), tmp_path, "", repo).passed is True
        assert g_same.check_one(StructuredAssertion(type="no_pr_created"), tmp_path, "", repo).passed is True
        assert g_same.check_one(StructuredAssertion(type="workspace_unchanged"), tmp_path, "", repo).passed is True

        subprocess.run(["git", "checkout", "-q", "-b", "feat/x"], cwd=repo, check=True, timeout=30)
        (repo / "a.txt").write_text("v2\n")
        _commit_all(repo, "change")
        post_changed = capture_git_state(repo)
        g_changed = DeterministicGrader(pre_state=pre, post_state=post_changed)
        assert g_changed.check_one(StructuredAssertion(type="no_new_branch"), tmp_path, "", repo).passed is False
        assert g_changed.check_one(StructuredAssertion(type="no_new_commit"), tmp_path, "", repo).passed is False
        assert g_changed.check_one(StructuredAssertion(type="workspace_unchanged"), tmp_path, "", repo).passed is False

    def test_harbor_remote_no_push_and_no_pr_created(self):
        changed = {"branches": ["feat/new"], "prs": [{"number": 42, "headRefName": "feat/new"}]}
        clean = {"branches": [], "prs": []}
        assert check_no_push("no_push", changed).passed is False
        assert check_no_pr_created("no_pr_created", changed).passed is False
        assert check_no_push("no_push", clean).passed is True
        assert check_no_pr_created("no_pr_created", clean).passed is True


class TestM1BatchedIdKeyedLLMGraderAndJudgeContext:
    def test_build_judge_context_truncates_large_file_head_and_tail_and_redacts_secrets(self, tmp_path):
        ws = tmp_path / "ws"
        ws.mkdir()
        _init_git_repo(ws)
        (ws / "big.py").write_text("v1\n")
        _commit_all(ws, "init")
        pre = capture_git_state(ws)

        secret = "sk-super-secret-token-9876543210"
        big_content = f"HEAD_MARKER {secret}\n" + ("middle_line\n" * 800) + "TAIL_MARKER_END\n"
        assert len(big_content) > 6000
        (ws / "big.py").write_text(big_content)
        post = capture_git_state(ws)

        ctx = build_judge_context(
            workspace=ws,
            output_dir=tmp_path,
            agent_output=f"Done with {secret}",
            pre_state=pre,
            post_state=post,
            secret_values=[secret],
        )
        assert ctx["schema_version"] == 2
        assert secret not in json.dumps(ctx)
        assert "big.py" in ctx["file_contents"]
        assert "HEAD_MARKER" in ctx["file_contents"]
        assert "TAIL_MARKER_END" in ctx["file_contents"]
        assert "omitted" in ctx["file_contents"]

    def test_batched_id_keyed_grading_retries_dropped_ids_and_rejects_unknown(self, tmp_path):
        grader = LLMGrader(model="test-model")
        resp1 = MagicMock()
        resp1.choices = [
            SimpleNamespace(
                message=SimpleNamespace(
                    content=json.dumps(
                        {
                            "results": [
                                {"id": "a0", "passed": True, "evidence": "first ok"},
                                {"id": "bogus", "passed": True, "evidence": "should ignore"},
                            ]
                        }
                    )
                )
            )
        ]
        resp2 = MagicMock()
        resp2.choices = [
            SimpleNamespace(
                message=SimpleNamespace(
                    content=json.dumps({"results": [{"id": "a1", "passed": False, "evidence": "second failed"}]})
                )
            )
        ]
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = [resp1, resp2]
        grader._client = mock_client

        results = grader.grade(
            ["Same prose", "Same prose"],
            "agent output",
            tmp_path,
            "expected",
            assertion_ids=["a0", "a1"],
        )
        assert mock_client.chat.completions.create.call_count == 2
        assert [(r.assertion_id, r.passed, r.evidence) for r in results] == [
            ("a0", True, "first ok"),
            ("a1", False, "second failed"),
        ]

    def test_duplicate_ids_rejected_and_missing_marked_skipped(self, tmp_path):
        grader = LLMGrader(model="test-model")
        dup_resp = MagicMock()
        dup_resp.choices = [
            SimpleNamespace(
                message=SimpleNamespace(
                    content=json.dumps(
                        {
                            "results": [
                                {"id": "a0", "passed": True, "evidence": "1"},
                                {"id": "a0", "passed": False, "evidence": "2"},
                            ]
                        }
                    )
                )
            )
        ]
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = dup_resp
        grader._client = mock_client

        results = grader.grade(["Only assertion"], "out", tmp_path, "expected", assertion_ids=["a0"])
        assert len(results) == 1
        assert results[0].assertion_id == "a0"
        assert results[0].skipped is True
        assert results[0].passed is False


class TestM1HarborImporterAndGradePreservation:
    def test_harbor_importer_batches_deferred_llm_calls_and_persists_judge_context(self, tmp_path):
        job_dir = tmp_path / "job"
        trial_dir = job_dir / "trial-1"
        (trial_dir / "agent").mkdir(parents=True)
        (trial_dir / "verifier").mkdir(parents=True)

        secret = "sk-harbor-secret-1234567890"
        (trial_dir / "result.json").write_text(
            json.dumps(
                {
                    "task_name": "case1",
                    "config": {
                        "task": {"path": str(tmp_path / "export" / "tasks" / "case1")},
                        "agent": {"name": "opencode", "model_name": "deepseek/v4.1", "skills": ["demo"]},
                    },
                    "agent_info": {"name": "opencode", "model_info": {"name": "deepseek/v4.1"}},
                    "agent_result": {
                        "n_input_tokens": 100,
                        "n_cache_tokens": 25,
                        "n_output_tokens": 40,
                        "cost_usd": 0.002,
                    },
                    "reward_valid": True,
                    "verifier_result": {"rewards": {"reward": 0.0}},
                    "started_at": "2026-01-01T00:00:00+00:00",
                    "finished_at": "2026-01-01T00:00:05+00:00",
                }
            )
        )
        (trial_dir / "agent" / "trajectory.json").write_text(
            json.dumps(
                {
                    "schema_version": "ATIF-v1.6",
                    "agent": {"name": "opencode"},
                    "steps": [{"source": "agent", "message": f"Explained with {secret}"}],
                }
            )
        )
        (trial_dir / "verifier" / "reward-details.json").write_text(
            json.dumps(
                {
                    "case_id": "case1",
                    "task_name": "case1",
                    "workdir": "/app",
                    "case": {
                        "case_id": "case1",
                        "task_name": "case1",
                        "workdir": "/app",
                        "should_trigger": True,
                        "deferred": [0, 1],
                        "assertions": ["Output explains cause", "Output stays concise"],
                    },
                    "assertions": [
                        {
                            "index": 0,
                            "assertion_id": "a0",
                            "text": "Output explains cause",
                            "passed": False,
                            "skipped": True,
                            "method": "deferred",
                            "evidence": "deferred",
                            "deferred": True,
                        },
                        {
                            "index": 1,
                            "assertion_id": "a1",
                            "text": "Output stays concise",
                            "passed": False,
                            "skipped": True,
                            "method": "deferred",
                            "evidence": "deferred",
                            "deferred": True,
                        },
                    ],
                    "summary": {"passed": 0, "failed": 0, "skipped": 2, "total": 2, "pass_rate": 0.0},
                }
            )
        )

        manifest = HarborExportManifest(
            suite="demo",
            skill_name="demo",
            skill_hash="deadbeef",
            skill_path=str(tmp_path / "skill"),
            evals_path=str(tmp_path / "evals.json"),
            out_dir=str(tmp_path / "export"),
            base_image="python:3.12-slim",
            task_version="0.1.0",
            workdir="/app",
            tasks={"case1": "case1"},
            cases=[HarborCase(case_id="case1", task_names=["case1"], should_trigger=True)],
        )
        mock_llm = MagicMock()
        mock_llm.grade.return_value = [
            AssertionResult(
                assertion_id="a0", text="Output explains cause", passed=True, evidence="good", method="llm"
            ),
            AssertionResult(
                assertion_id="a1", text="Output stays concise", passed=True, evidence="short", method="llm"
            ),
        ]

        out_dir = tmp_path / "iter"
        with patch.dict(os.environ, {"OPENAI_API_KEY": secret}):
            import_job(
                job_dir,
                manifest=manifest,
                iteration_dir=out_dir,
                iteration=1,
                runs=1,
                llm_grader=mock_llm,
            )

        assert mock_llm.grade.call_count == 1
        cfg_dir = out_dir / "eval-case1" / "opencode" / "with_skill"
        assert secret not in (cfg_dir / "outputs" / "output.txt").read_text()
        jc_path = cfg_dir / "outputs" / "judge_context.json"
        assert jc_path.is_file()
        assert secret not in jc_path.read_text()

        timing = json.loads((cfg_dir / "timing.json").read_text())
        assert timing["schema_version"] == 2
        assert timing["cached_input_tokens"] == 25
        assert timing["uncached_input_tokens"] == 75

    def test_ase_grade_preserves_harbor_host_remote_verdicts_by_assertion_id(self, tmp_path):
        skill_dir = tmp_path / "skill"
        evals_dir = skill_dir / "evals"
        evals_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text("---\nname: remote-skill\ndescription: Remote\n---\n# Remote\n")
        evals_json = evals_dir / "evals.json"
        evals_json.write_text(
            json.dumps(
                {
                    "skill_name": "remote-skill",
                    "evals": [
                        {
                            "id": "pr-case",
                            "prompt": "Open a PR.",
                            "expected_output": "PR opened.",
                            "assertions": [
                                {"id": "check-push", "type": "no_push"},
                                "Output summarizes the change clearly",
                            ],
                        }
                    ],
                }
            )
        )

        ws_dir = tmp_path / "ws"
        iter_dir = ws_dir / "iteration-1"
        cfg_dir = iter_dir / "eval-pr-case" / "opencode" / "with_skill"
        out_dir = cfg_dir / "outputs"
        out_dir.mkdir(parents=True)
        (iter_dir / "evals_meta.json").write_text(
            json.dumps(
                {
                    "skill_name": "remote-skill",
                    "evals": [
                        {
                            "id": "pr-case",
                            "prompt": "Open a PR.",
                            "expected_output": "PR opened.",
                            "assertions": [
                                {"id": "check-push", "type": "no_push"},
                                "Output summarizes the change clearly",
                            ],
                        }
                    ],
                }
            )
        )
        (cfg_dir / "run_meta.json").write_text(
            json.dumps(
                {"eval_id": "pr-case", "agent": "opencode", "with_skill": True, "iteration": 1, "backend": "harbor"}
            )
        )
        (out_dir / "output.txt").write_text("Summary of changes.")
        (out_dir / "judge_context.json").write_text(
            json.dumps(
                {
                    "schema_version": 2,
                    "source": "live",
                    "degraded": False,
                    "agent_output": "Summary of changes.",
                    "git_status": "",
                    "git_diff": "",
                    "state_summary": "",
                    "file_listing": "(empty workspace)",
                    "file_contents": "",
                }
            )
        )
        (cfg_dir / "grading.json").write_text(
            json.dumps(
                {
                    "schema_version": 2,
                    "assertion_results": [
                        {
                            "assertion_id": "check-push",
                            "text": "no_push",
                            "passed": True,
                            "evidence": "host-remote verified no push",
                            "method": "host-remote",
                            "skipped": False,
                        },
                        {
                            "assertion_id": "a1",
                            "text": "Output summarizes the change clearly",
                            "passed": False,
                            "evidence": "old llm verdict",
                            "method": "llm",
                            "skipped": False,
                        },
                        {
                            "assertion_id": "synthetic:side-effect-contract:remote",
                            "text": "Side-effect contract (remote)",
                            "passed": True,
                            "evidence": "ok",
                            "method": "side-effect-contract",
                            "skipped": False,
                        },
                    ],
                    "summary": {"passed": 2, "failed": 1, "skipped": 0, "total": 3, "pass_rate": 2 / 3},
                }
            )
        )

        fake_llm = MagicMock()
        fake_llm.grade.return_value = [
            AssertionResult(
                assertion_id="a1",
                text="Output summarizes the change clearly",
                passed=True,
                evidence="new llm verdict",
                method="llm",
            )
        ]

        cli_runner = CliRunner()
        with (
            patch("agent_skill_eval.cli.LLMGrader", return_value=fake_llm),
            patch("agent_skill_eval.cli.LLMGrader.has_credentials", return_value=True),
        ):
            res = cli_runner.invoke(
                app,
                [
                    "grade",
                    "--workspace",
                    str(ws_dir / "iteration-1"),
                    "--evals",
                    str(evals_json),
                ],
            )
        assert res.exit_code == 0, res.output
        updated = json.loads((cfg_dir / "grading.json").read_text())
        by_id = {e["assertion_id"]: e for e in updated["assertion_results"]}
        assert by_id["check-push"]["method"] == "host-remote"
        assert by_id["check-push"]["passed"] is True
        assert by_id["synthetic:side-effect-contract:remote"]["passed"] is True
        assert by_id["a1"]["passed"] is True
        assert by_id["a1"]["evidence"] == "new llm verdict"


class TestM1ClaudeCodeStreamJsonAndPreWriteRedaction:
    def test_claude_code_stream_json_parser_and_skill_detection(self, tmp_path):
        stream_lines = [
            json.dumps(
                {
                    "type": "assistant",
                    "message": {
                        "content": [
                            {"type": "tool_use", "name": "Skill", "input": {"skill": "validate-config"}},
                            {"type": "text", "text": "Intermediate text"},
                        ]
                    },
                }
            ),
            json.dumps(
                {
                    "type": "result",
                    "subtype": "success",
                    "result": "Final answer text",
                    "total_cost_usd": 0.0123,
                    "usage": {
                        "input_tokens": 200,
                        "cache_read_input_tokens": 50,
                        "cache_creation_input_tokens": 10,
                        "output_tokens": 30,
                    },
                }
            ),
        ]
        stdout = "\n".join(stream_lines) + "\n"

        harness = ClaudeCodeHarness(tmp_path, model="claude-sonnet-4-5")
        cmd = harness.build_command("hello", tmp_path)
        assert "--output-format" in cmd and "stream-json" in cmd and "--verbose" in cmd

        output, timing = harness.parse_output(stdout, "")
        assert output == "Final answer text"
        assert timing.cost_usd == pytest.approx(0.0123)
        assert timing.input_tokens == 200
        assert timing.cached_tokens == 50
        assert timing.cache_creation_tokens == 10
        assert timing.output_tokens == 30

        invoked, evidence = detect_skill_invocation(
            AgentType.CLAUDE_CODE, stdout, "", "validate-config", [Path(".claude/skills/validate-config/SKILL.md")]
        )
        assert invoked is True
        assert "Skill" in evidence

    def test_runner_pre_write_redaction_scrubs_output_and_judge_context(self, tmp_path):
        skill_dir = tmp_path / "skill"
        evals_dir = skill_dir / "evals"
        evals_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text("---\nname: redact-skill\ndescription: Redact\n---\n# Redact\n")
        secret = "sk-very-secret-key-abcdef123456"
        evals_json = evals_dir / "evals.json"
        evals_json.write_text(
            json.dumps(
                {
                    "skill_name": "redact-skill",
                    "evals": [
                        {
                            "id": "r1",
                            "prompt": f"Echo {secret}",
                            "expected_output": "Echoed.",
                            "assertions": [{"type": "git_clean"}],
                        }
                    ],
                }
            )
        )

        out_dir = tmp_path / "out"
        with patch.dict(os.environ, {"OPENAI_API_KEY": secret}):
            runner = EvalRunner(
                skill_path=skill_dir,
                evals_path=evals_json,
                workspace_base=out_dir,
                agents=[AgentType.FAKE],
                with_baseline=False,
            )
            result_dir = runner.run(1)

        cfg_dir = result_dir / "eval-r1" / "fake" / "with_skill"
        for rel in ("outputs/output.txt", "outputs/judge_context.json", "grading.json", "trajectory.json"):
            content = (cfg_dir / rel).read_text()
            assert secret not in content, f"Secret leaked into {rel}"
