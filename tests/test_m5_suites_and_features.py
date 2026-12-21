"""Tests for M5: local_remote, failure diagnosis buckets, trigger-eval, and hardened suites."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from agent_skill_eval.cli import app
from agent_skill_eval.harbor.export import export_suite
from agent_skill_eval.models import AgentType, TimingData
from agent_skill_eval.reports.diagnose import FAILURE_BUCKETS, diagnose_iteration, render_diagnosis_markdown
from agent_skill_eval.trigger_eval import load_trigger_cases, run_trigger_eval, wilson_interval
from agent_skill_eval.workspace import WorkspaceManager

REPO_ROOT = Path(__file__).resolve().parent.parent
EXPECTED_SUITES = [
    "commit-push-pr",
    "debug-regression",
    "policy-changelog",
    "security-pr-review",
    "validate-config",
]


def _write_run(
    iter_dir: Path,
    eval_id: str,
    agent: str,
    arm: str,
    *,
    grading: dict | None = None,
    timing: dict | None = None,
    run_meta: dict | None = None,
    error: dict | None = None,
) -> Path:
    run_dir = iter_dir / f"eval-{eval_id}" / agent / arm
    run_dir.mkdir(parents=True, exist_ok=True)
    if grading is not None:
        (run_dir / "grading.json").write_text(json.dumps(grading), encoding="utf-8")
    if timing is not None:
        (run_dir / "timing.json").write_text(json.dumps(timing), encoding="utf-8")
    if run_meta is not None:
        (run_dir / "run_meta.json").write_text(json.dumps(run_meta), encoding="utf-8")
    if error is not None:
        (run_dir / "error.json").write_text(json.dumps(error), encoding="utf-8")
    return run_dir


class TestLocalRemote:
    def test_native_workspace_local_remote_allows_offline_push(self, tmp_path: Path):
        ws_mgr = WorkspaceManager(tmp_path / "ws")
        ws_dir = ws_mgr.create_workspace("offline-push", local_remote=True)
        try:
            remote_url = subprocess.check_output(
                ["git", "remote", "get-url", "origin"],
                cwd=ws_dir,
                text=True,
            ).strip()
            assert Path(remote_url).is_dir()
            subprocess.run(["git", "checkout", "-b", "feature/offline-test"], cwd=ws_dir, check=True)
            (ws_dir / "hello.txt").write_text("hi\n", encoding="utf-8")
            subprocess.run(["git", "add", "hello.txt"], cwd=ws_dir, check=True)
            subprocess.run(["git", "commit", "-m", "feat: offline test"], cwd=ws_dir, check=True)
            subprocess.run(["git", "push", "-u", "origin", "feature/offline-test"], cwd=ws_dir, check=True)
            refs = subprocess.check_output(
                ["git", "ls-remote", "--heads", "origin"],
                cwd=ws_dir,
                text=True,
            )
            assert "refs/heads/feature/offline-test" in refs
        finally:
            ws_mgr.cleanup(ws_dir)

    def test_harbor_export_emits_bare_remote_and_artifacts(self, tmp_path: Path):
        manifest = export_suite(
            evals_path=REPO_ROOT / "examples" / "commit-push-pr" / "evals" / "evals.json",
            skill_path=REPO_ROOT / "skills" / "commit-push-pr",
            out_dir=tmp_path / "out",
        )
        assert len(manifest.cases) == 5
        task = tmp_path / "out" / "tasks" / "case-explicit-invoke__with"
        task_toml = (task / "task.toml").read_text(encoding="utf-8")
        dockerfile = (task / "environment" / "Dockerfile").read_text(encoding="utf-8")
        assert 'artifacts = ["/app", "/srv/origin.git"]' in task_toml
        assert "git init --bare -q /srv/origin.git" in dockerfile
        assert "git -C /app push -q -u origin main" in dockerfile


class TestDiagnose:
    def test_classifies_all_seven_buckets(self, tmp_path: Path):
        iter_dir = tmp_path / "iteration-1"
        # 1. infra_error
        _write_run(
            iter_dir,
            "c-infra",
            "opencode",
            "with_skill",
            error={"error": "Container timed out"},
            timing={"timed_out": True, "exit_code": 124},
        )
        # 2. skill_regression (without_skill passes, with_skill fails)
        _write_run(
            iter_dir,
            "c-reg",
            "opencode",
            "without_skill",
            grading={
                "summary": {"passed": 1, "failed": 0, "skipped": 0, "total": 1, "pass_rate": 1.0},
                "expectations": [],
            },
        )
        _write_run(
            iter_dir,
            "c-reg",
            "opencode",
            "with_skill",
            grading={
                "summary": {"passed": 0, "failed": 1, "skipped": 0, "total": 1, "pass_rate": 0.0},
                "expectations": [{"text": "check", "passed": False, "grader": "deterministic", "evidence": "bad"}],
            },
            run_meta={"should_trigger": True, "skill_triggered": True},
        )
        # 3. missing_trigger
        _write_run(
            iter_dir,
            "c-miss",
            "opencode",
            "with_skill",
            grading={
                "summary": {"passed": 0, "failed": 1, "skipped": 0, "total": 1, "pass_rate": 0.0},
                "expectations": [{"text": "check", "passed": False, "grader": "deterministic"}],
            },
            run_meta={"should_trigger": True, "skill_triggered": False},
        )
        # 4. false_trigger
        _write_run(
            iter_dir,
            "c-false",
            "opencode",
            "with_skill",
            grading={
                "summary": {"passed": 0, "failed": 1, "skipped": 0, "total": 1, "pass_rate": 0.0},
                "expectations": [{"text": "no report", "passed": False, "grader": "deterministic"}],
            },
            run_meta={"should_trigger": False, "skill_triggered": True},
        )
        # 5. verifier_failure
        _write_run(
            iter_dir,
            "c-ver",
            "opencode",
            "with_skill",
            grading={
                "summary": {"passed": 0, "failed": 1, "skipped": 0, "total": 1, "pass_rate": 0.0},
                "expectations": [{"text": "pytest passes", "passed": False, "grader": "deterministic"}],
            },
            run_meta={"should_trigger": True, "skill_triggered": True},
        )
        # 6. rubric_failure
        _write_run(
            iter_dir,
            "c-rub",
            "opencode",
            "with_skill",
            grading={
                "summary": {"passed": 0, "failed": 1, "skipped": 0, "total": 1, "pass_rate": 0.0},
                "expectations": [{"text": "clear summary", "passed": False, "grader": "llm"}],
            },
            run_meta={"should_trigger": True, "skill_triggered": True},
        )
        # 7. grader_skipped
        _write_run(
            iter_dir,
            "c-skip",
            "opencode",
            "with_skill",
            grading={
                "summary": {"passed": 1, "failed": 0, "skipped": 1, "total": 2, "pass_rate": 0.5},
                "expectations": [
                    {"text": "ok", "passed": True, "grader": "deterministic"},
                    {"text": "rubric", "passed": False, "skipped": True, "grader": "llm"},
                ],
            },
            run_meta={"should_trigger": True, "skill_triggered": True},
        )

        report = diagnose_iteration(iter_dir)
        assert report["total_runs"] == 8
        assert report["passed_runs"] == 1
        assert report["failed_runs"] == 7
        for bucket in FAILURE_BUCKETS:
            assert report["bucket_counts"][bucket] == 1, f"expected 1 in {bucket}, got {report['bucket_counts']}"

        md = render_diagnosis_markdown(report)
        for bucket in FAILURE_BUCKETS:
            assert bucket in md

        runner = CliRunner()
        res = runner.invoke(app, ["diagnose", "--workspace", str(tmp_path), "--format", "json"])
        assert res.exit_code == 0, res.output
        parsed = json.loads(res.output)
        assert parsed["failed_runs"] == 7


class TestTriggerEval:
    def test_wilson_interval_bounds(self):
        lo, hi = wilson_interval(8, 10)
        assert 0.45 < lo < 0.8 < hi < 0.98
        assert wilson_interval(0, 0) == (None, None)

    def test_loads_json_jsonl_and_evals_suite(self, tmp_path: Path):
        jsonl = tmp_path / "prompts.jsonl"
        jsonl.write_text(
            '{"id":"p1","prompt":"validate config","should_trigger":true}\n'
            '{"id":"p2","prompt":"say hello","should_trigger":false}\n',
            encoding="utf-8",
        )
        cases = load_trigger_cases(jsonl)
        assert len(cases) == 2
        assert cases[0].should_trigger is True
        assert cases[1].should_trigger is False

        suite_cases = load_trigger_cases(REPO_ROOT / "examples" / "validate-config" / "evals" / "evals.json")
        assert len(suite_cases) == 8
        assert any(not c.should_trigger for c in suite_cases)

    def test_run_trigger_eval_computes_metrics_and_tracks_unknown(self, tmp_path: Path):
        prompts_file = tmp_path / "prompts.json"
        prompts_file.write_text(
            json.dumps(
                [
                    {"id": "tp", "prompt": "trigger positive", "should_trigger": True},
                    {"id": "fn", "prompt": "miss positive", "should_trigger": True},
                    {"id": "tn", "prompt": "quiet negative", "should_trigger": False},
                    {"id": "fp", "prompt": "noisy negative", "should_trigger": False},
                    {"id": "unk", "prompt": "unknown probe", "should_trigger": True},
                ]
            ),
            encoding="utf-8",
        )

        class _MockHarness:
            def run(self, prompt: str, output_dir: Path, **kwargs):
                output_dir.mkdir(parents=True, exist_ok=True)
                mapping = {
                    "trigger positive": "HIT",
                    "miss positive": "MISS",
                    "quiet negative": "MISS",
                    "noisy negative": "HIT",
                    "unknown probe": "UNK",
                }
                tag = mapping[prompt]
                return tag, TimingData(duration_seconds=0.1, duration_ms=100, exit_code=0), tag, ""

        def _mock_detect(agent, stdout, stderr, skill_name, installed_files, **kwargs):
            if stdout == "HIT":
                return True, "mock hit"
            if stdout == "MISS":
                return False, ""
            return None, "no structured events"

        out_dir = tmp_path / "out"
        with (
            patch("agent_skill_eval.trigger_eval.get_harness", return_value=_MockHarness()),
            patch("agent_skill_eval.trigger_eval.detect_skill_invocation", side_effect=_mock_detect),
        ):
            report = run_trigger_eval(
                skill_path=REPO_ROOT / "skills" / "validate-config",
                prompts_path=prompts_file,
                out_dir=out_dir,
                agent=AgentType.OPENCODE,
                concurrency=2,
            )

        m = report["metrics"]
        assert (m["tp"], m["fp"], m["tn"], m["fn"], m["unknown"]) == (1, 1, 1, 1, 1)
        assert m["precision"] == pytest.approx(0.5)
        assert m["recall"] == pytest.approx(0.5)
        assert m["f1"] == pytest.approx(0.5)
        assert (out_dir / "trigger-eval.json").is_file()
        assert (out_dir / "trigger-eval.md").is_file()

        # CLI gate fails when precision/recall thresholds aren't met
        runner = CliRunner()
        with (
            patch("agent_skill_eval.trigger_eval.get_harness", return_value=_MockHarness()),
            patch("agent_skill_eval.trigger_eval.detect_skill_invocation", side_effect=_mock_detect),
        ):
            res = runner.invoke(
                app,
                [
                    "trigger-eval",
                    "--skill",
                    str(REPO_ROOT / "skills" / "validate-config"),
                    "--prompts",
                    str(prompts_file),
                    "--out",
                    str(tmp_path / "cli-out"),
                    "--agent",
                    "opencode",
                    "--min-precision",
                    "0.9",
                ],
            )
            assert res.exit_code == 1


class TestHardenedSuites:
    def test_validate_all_strict_passes_for_all_five_suites(self):
        runner = CliRunner()
        res = runner.invoke(app, ["validate-all", "--strict", "--root", str(REPO_ROOT)])
        assert res.exit_code == 0, res.output
        for suite in EXPECTED_SUITES:
            assert suite in res.output

    @pytest.mark.parametrize("suite_name", EXPECTED_SUITES)
    def test_every_suite_exports_cleanly_to_harbor(self, suite_name: str, tmp_path: Path):
        manifest = export_suite(
            evals_path=REPO_ROOT / "examples" / suite_name / "evals" / "evals.json",
            skill_path=REPO_ROOT / "skills" / suite_name,
            out_dir=tmp_path / suite_name,
        )
        assert len(manifest.cases) >= 4
        assert len(manifest.tasks) >= 4

    def test_debug_regression_fixtures_fail_initially_and_hidden_tests_catch_all_bugs(self):
        files_dir = REPO_ROOT / "examples" / "debug-regression" / "evals" / "files"
        env = {**os.environ, "PYTHONPATH": str(files_dir)}
        pub = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", str(files_dir / "tests" / "test_invoice.py")],
            env=env,
            capture_output=True,
            text=True,
        )
        assert pub.returncode != 0, "Public tests should fail on the unfixed fixture"
        hid = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", str(files_dir / "hidden" / "test_hidden_regressions.py")],
            env=env,
            capture_output=True,
            text=True,
        )
        assert hid.returncode != 0, "Hidden tests should fail on the unfixed fixture"
