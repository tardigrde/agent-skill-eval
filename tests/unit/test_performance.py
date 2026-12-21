"""M3 performance & orchestration regression tests."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from agent_skill_eval.backends.harbor.images import (
    ensure_cached_images,
    env_image_tag,
    verifier_image_tag,
)
from agent_skill_eval.cli import app
from agent_skill_eval.harbor.export import export_suite
from agent_skill_eval.harbor.importer import import_job
from agent_skill_eval.harbor.run import HarborRunOptions, _job_name, run_harbor
from agent_skill_eval.models import AssertionResult, EvalCase, StructuredAssertion
from agent_skill_eval.runner import _needs_remote_probe
from agent_skill_eval.workspace import WorkspaceManager

FIXTURES = Path(__file__).parents[1] / "fixtures"
EVALS = FIXTURES / "evals" / "format-json.json"
SKILL = FIXTURES / "skills" / "format-json"


class TestSharedCachedDockerImages:
    def test_deterministic_content_hashed_tags(self) -> None:
        t1 = env_image_tag("python:3.12-slim")
        t2 = env_image_tag("python:3.12-slim")
        t3 = env_image_tag("node:22-slim")
        assert t1 == t2
        assert t1 != t3
        assert t1.startswith("ase-env:")
        assert verifier_image_tag().startswith("ase-verifier:")

    def test_ensure_cached_images_reuses_existing_and_builds_missing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls: list[list[str]] = []

        def fake_run_cmd(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
            calls.append(cmd)
            if cmd[1:3] == ["image", "inspect"]:
                # Pretend env image exists, verifier image missing
                rc = 0 if cmd[3].startswith("ase-env:") else 1
                return subprocess.CompletedProcess(cmd, rc, stdout="", stderr="")
            if cmd[1] == "build":
                return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="unexpected")

        monkeypatch.setattr("agent_skill_eval.backends.harbor.images.run_cmd", fake_run_cmd)
        monkeypatch.delenv("ASE_DISABLE_IMAGE_CACHE", raising=False)
        for proxy_key in ("http_proxy", "https_proxy", "no_proxy", "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY"):
            monkeypatch.delenv(proxy_key, raising=False)

        env_tag, verifier_tag = ensure_cached_images("python:3.12-slim", docker_bin="docker")
        assert env_tag == env_image_tag("python:3.12-slim")
        assert verifier_tag == verifier_image_tag()
        build_calls = [c for c in calls if c[1] == "build"]
        assert len(build_calls) == 1
        t_idx = build_calls[0].index("-t")
        assert build_calls[0][t_idx + 1] == verifier_tag

    def test_build_image_forwards_proxy_build_args(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls: list[list[str]] = []

        def fake_run_cmd(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
            calls.append(cmd)
            if cmd[1:3] == ["image", "inspect"]:
                return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

        monkeypatch.setattr("agent_skill_eval.backends.harbor.images.run_cmd", fake_run_cmd)
        monkeypatch.delenv("ASE_DISABLE_IMAGE_CACHE", raising=False)
        for proxy_key in ("http_proxy", "https_proxy", "no_proxy", "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY"):
            monkeypatch.delenv(proxy_key, raising=False)
        monkeypatch.setenv("https_proxy", "http://user:secret@proxy.internal:3128")
        monkeypatch.setenv("no_proxy", "localhost,127.0.0.1")

        ensure_cached_images("python:3.12-slim", docker_bin="docker")
        build_calls = [c for c in calls if c[1] == "build"]
        assert build_calls
        for cmd in build_calls:
            assert "--build-arg" in cmd
            assert "https_proxy" in cmd
            assert "no_proxy" in cmd
            # Proxy URL values (which may contain credentials) must never appear in argv.
            assert all("secret" not in arg and "proxy.internal" not in arg for arg in cmd)

    def test_export_with_prebuilt_images_skips_apt_and_pip(self, tmp_path: Path) -> None:
        export_suite(
            evals_path=EVALS,
            skill_path=SKILL,
            out_dir=tmp_path / "out",
            prebuilt_env_image="ase-env:deadbeef1234",
            prebuilt_verifier_image="ase-verifier:cafebabe5678",
        )
        task_dir = tmp_path / "out" / "tasks" / "case-content-contains"
        env_df = (task_dir / "environment" / "Dockerfile").read_text(encoding="utf-8")
        tests_df = (task_dir / "tests" / "Dockerfile").read_text(encoding="utf-8")

        assert env_df.startswith("FROM ase-env:deadbeef1234\n")
        assert "apt-get" not in env_df
        assert tests_df.startswith("FROM ase-verifier:cafebabe5678\n")
        assert "apt-get" not in tests_df
        assert "pip install" not in tests_df


class TestHarborOrchestrationAndHygiene:
    def test_job_name_truncates_skill_prefix_not_agent_or_arm_suffix(self) -> None:
        long_skill = "super-long-enterprise-skill-name-" * 5
        with_name = _job_name(long_skill, agent=type("A", (), {"value": "claude-code"})(), with_skill=True)  # type: ignore[arg-type]
        without_name = _job_name(long_skill, agent=type("A", (), {"value": "claude-code"})(), with_skill=False)  # type: ignore[arg-type]
        assert len(with_name) <= 80
        assert len(without_name) <= 80
        assert with_name.endswith("__claude-code__with_skill")
        assert without_name.endswith("__claude-code__without_skill")
        assert with_name != without_name

    def _write_timing_fake_harbor(self, tmp_path: Path) -> tuple[Path, Path, Path]:
        from tests.harbor.test_harbor_run import _write_template

        template = _write_template(tmp_path)
        events_log = tmp_path / "harbor-timing.jsonl"
        fake_script = tmp_path / "fake-harbor"
        fake_script.write_text(
            f"""#!{sys.executable}
import json, os, shutil, sys, time
from pathlib import Path
import yaml

args = sys.argv[1:]
config = yaml.safe_load(Path(args[args.index("-c") + 1]).read_text())
job_name = config["job_name"]
started = time.monotonic()
time.sleep(0.25)
finished = time.monotonic()

with open({str(events_log)!r}, "a", encoding="utf-8") as f:
    f.write(json.dumps({{
        "job_name": job_name,
        "n_concurrent_trials": config["n_concurrent_trials"],
        "started": started,
        "finished": finished,
    }}) + "\\n")

job_dir = Path(config["jobs_dir"]) / job_name
shutil.copytree({str(template)!r}, job_dir)
with_skill = "without_skill" not in job_name
trial = next(path for path in job_dir.iterdir() if path.is_dir())
result = json.loads((trial / "result.json").read_text())
result["config"]["agent"]["skills"] = ["/tmp/demo"] if with_skill else []
(trial / "result.json").write_text(json.dumps(result))
""",
            encoding="utf-8",
        )
        fake_script.chmod(0o755)
        return fake_script, events_log, template

    def test_parallel_arms_for_local_suite_with_progress_and_run_scoped_dirs(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from agent_skill_eval.models import AgentType

        fake_script, events_log, _ = self._write_timing_fake_harbor(tmp_path)
        monkeypatch.setattr("agent_skill_eval.harbor.run.require_harbor", lambda: "0.26.0")

        iteration_dir = run_harbor(
            HarborRunOptions(
                evals_path=EVALS,
                skill_path=SKILL,
                workspace=tmp_path / "ws",
                agents=[AgentType.OPENCODE],
                agent_models={AgentType.OPENCODE: "openrouter/deepseek/deepseek-v4.1-flash"},
                concurrency=4,
                harbor_bin=str(fake_script),
                use_image_cache=False,
            )
        )

        records = [json.loads(line) for line in events_log.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(records) == 2
        # Overlapping execution intervals prove both arms ran in parallel!
        assert max(r["started"] for r in records) < min(r["finished"] for r in records)
        # Global concurrency 4 divided across 2 parallel arm jobs -> 2 trials/job.
        assert all(r["n_concurrent_trials"] == 2 for r in records)

        # Progress log emitted and run-scoped exports/configs created.
        progress_path = iteration_dir / "progress.jsonl"
        assert progress_path.is_file()
        events = [json.loads(line)["event"] for line in progress_path.read_text(encoding="utf-8").splitlines()]
        assert "suite_started" in events
        assert "harbor_job_started" in events
        assert "harbor_job_finished" in events
        assert "suite_completed" in events

        summary = json.loads((iteration_dir / "summary.json").read_text(encoding="utf-8"))
        run_id = summary["run_id"]
        assert (iteration_dir / "harbor" / "exports" / run_id / "manifest.json").is_file()
        assert (iteration_dir / "harbor" / "configs" / run_id).is_dir()
        assert not (iteration_dir / ".iteration.lock").exists()

    def test_live_source_repo_serializes_harbor_arms(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        from agent_skill_eval.models import AgentType, GitStateSnapshot

        fake_script, events_log, _ = self._write_timing_fake_harbor(tmp_path)
        monkeypatch.setattr("agent_skill_eval.harbor.run.require_harbor", lambda: "0.26.0")
        monkeypatch.setattr(
            "agent_skill_eval.harbor.run.snapshot_remote",
            lambda _repo: GitStateSnapshot(remote_branches=[], open_prs=[]),
        )

        run_harbor(
            HarborRunOptions(
                evals_path=EVALS,
                skill_path=SKILL,
                workspace=tmp_path / "ws",
                agents=[AgentType.OPENCODE],
                agent_models={AgentType.OPENCODE: "openrouter/deepseek/deepseek-v4.1-flash"},
                concurrency=4,
                source_repo="https://github.com/example/repo.git",
                harbor_bin=str(fake_script),
                use_image_cache=False,
            )
        )

        records = [json.loads(line) for line in events_log.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(records) == 2
        records.sort(key=lambda r: r["started"])
        # Strictly serialized when --source-repo is set.
        assert records[1]["started"] >= records[0]["finished"] - 0.01

    def test_iteration_lock_rejects_concurrent_harbor_writer(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from agent_skill_eval.models import AgentType

        monkeypatch.setattr("agent_skill_eval.harbor.run.require_harbor", lambda: "0.26.0")
        iteration_dir = tmp_path / "ws" / "format-json-workspace" / "iteration-1"
        iteration_dir.mkdir(parents=True)
        (iteration_dir / ".iteration.lock").write_text("pid=99999\n", encoding="utf-8")

        with pytest.raises(RuntimeError, match="Iteration lock already exists"):
            run_harbor(
                HarborRunOptions(
                    evals_path=EVALS,
                    skill_path=SKILL,
                    workspace=tmp_path / "ws",
                    agents=[AgentType.OPENCODE],
                    agent_models={AgentType.OPENCODE: "openrouter/deepseek/deepseek-v4.1-flash"},
                    use_image_cache=False,
                )
            )


class TestConcurrentGradingAndRunAllHarbor:
    def test_import_job_grades_trials_concurrently_with_one_batched_call_per_trial(self, tmp_path: Path) -> None:
        from tests.harbor.test_harbor_run import _write_template

        manifest = export_suite(evals_path=EVALS, skill_path=SKILL, out_dir=tmp_path / "export")
        template = _write_template(tmp_path)
        job_dir = tmp_path / "job"
        job_dir.mkdir()
        src_trial = next(p for p in template.iterdir() if p.is_dir())
        for idx in range(3):
            dest = job_dir / f"case-content-contains__t{idx}"
            import shutil

            shutil.copytree(src_trial, dest)
            details_path = dest / "verifier" / "reward-details.json"
            details = json.loads(details_path.read_text(encoding="utf-8"))
            details["case"]["assertions"] = [
                "First rubric check",
                "Second rubric check",
                "Third rubric check",
            ]
            details["case"]["deferred"] = [0, 1, 2]
            details["assertions"] = [
                {
                    "index": i,
                    "text": text,
                    "passed": False,
                    "skipped": True,
                    "method": "deferred",
                    "evidence": "deferred",
                    "deferred": True,
                }
                for i, text in enumerate(details["case"]["assertions"])
            ]
            details_path.write_text(json.dumps(details), encoding="utf-8")

        active = 0
        max_active = 0
        call_count = 0
        lock = threading.Lock()

        class _SlowBatchGrader:
            def grade(self, assertions: list[str], *_args: Any, assertion_ids: list[str] | None = None, **_kwargs: Any):
                nonlocal active, max_active, call_count
                with lock:
                    active += 1
                    call_count += 1
                    max_active = max(max_active, active)
                time.sleep(0.15)
                with lock:
                    active -= 1
                ids = assertion_ids or [f"a{i}" for i in range(len(assertions))]
                return [
                    AssertionResult(assertion_id=aid, text=txt, passed=True, evidence="ok", method="llm")
                    for aid, txt in zip(ids, assertions, strict=True)
                ]

        results = import_job(
            job_dir,
            manifest=manifest,
            iteration_dir=tmp_path / "iter",
            iteration=1,
            runs=3,
            llm_grader=_SlowBatchGrader(),
            grader_concurrency=3,
        )
        assert len(results) == 3
        assert call_count == 3  # 1 batched call per trial (3 trials, 9 assertions total)
        assert max_active >= 2  # Parallel grading happened!

    def test_run_all_backend_harbor_runs_discovered_suites(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from tests.harbor.test_harbor_run import _write_template

        repo = tmp_path / "repo"
        skill_dir = repo / "skills" / "format-json"
        evals_dir = skill_dir / "evals"
        evals_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text((SKILL / "SKILL.md").read_text(encoding="utf-8"), encoding="utf-8")
        evals_data = json.loads(EVALS.read_text(encoding="utf-8"))
        evals_data["evals"] = [c for c in evals_data["evals"] if c["id"] == "content-contains"]
        (evals_dir / "evals.json").write_text(json.dumps(evals_data), encoding="utf-8")

        template = _write_template(tmp_path)
        fake = tmp_path / "fake-harbor"
        fake.write_text(
            f"""#!{sys.executable}
import json, shutil, sys
from pathlib import Path
import yaml

args = sys.argv[1:]
config = yaml.safe_load(Path(args[args.index("-c") + 1]).read_text())
job_name = config["job_name"]
job_dir = Path(config["jobs_dir"]) / job_name
shutil.copytree({str(template)!r}, job_dir)
with_skill = "without_skill" not in job_name
trial = next(path for path in job_dir.iterdir() if path.is_dir())
result = json.loads((trial / "result.json").read_text())
result["config"]["agent"]["skills"] = ["/tmp/demo"] if with_skill else []
(trial / "result.json").write_text(json.dumps(result))
""",
            encoding="utf-8",
        )
        fake.chmod(0o755)
        monkeypatch.setattr("agent_skill_eval.harbor.run.require_harbor", lambda: "0.26.0")

        ws = tmp_path / "workspace"
        res = CliRunner().invoke(
            app,
            [
                "run-all",
                "--root",
                str(repo),
                "--backend",
                "harbor",
                "--agent",
                "opencode",
                "--agent-model",
                "opencode=openrouter/deepseek/deepseek-v4.1-flash",
                "--harbor-bin",
                str(fake),
                "--workspace",
                str(ws),
                "--grader-model",
                "",
            ],
        )
        assert res.exit_code == 0, res.output
        manifest = json.loads((ws / "run-all-iteration-1.json").read_text(encoding="utf-8"))
        assert manifest["backend"] == "harbor"
        assert len(manifest["suites"]) == 1
        assert manifest["suites"][0]["status"] == "ok"


class TestNativeMirrorCacheAndProbeSkipping:
    def test_mirror_cache_clones_and_restores_real_origin_url(self, tmp_path: Path) -> None:
        source = tmp_path / "upstream"
        source.mkdir()
        subprocess.run(["git", "init", "-b", "main"], cwd=source, check=True, capture_output=True)
        subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=source, check=True, capture_output=True)
        subprocess.run(["git", "config", "user.name", "Test"], cwd=source, check=True, capture_output=True)
        (source / "README.md").write_text("hello\n", encoding="utf-8")
        subprocess.run(["git", "add", "-A"], cwd=source, check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", "init"], cwd=source, check=True, capture_output=True)

        ws_base = tmp_path / "workspaces"
        mgr = WorkspaceManager(base_dir=ws_base, source_repo=str(source))
        w1 = mgr.create_workspace("case1")
        w2 = mgr.create_workspace("case2")

        assert (ws_base / ".ase-mirror-cache").is_dir()
        for w in (w1, w2):
            origin = subprocess.run(
                ["git", "remote", "get-url", "origin"],
                cwd=w,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
            assert origin == str(source)
            assert (w / "README.md").read_text(encoding="utf-8") == "hello\n"

    def test_needs_remote_probe_skips_static_and_local_only_cases(self) -> None:
        static_case = EvalCase(
            id="s1",
            prompt="p",
            expected_output="ok",
            side_effect_level="static",
            assertions=["The output contains `ok`"],
        )
        local_case = EvalCase(id="l1", prompt="p", expected_output="ok", side_effect_level="local-only", assertions=[])
        live_case = EvalCase(id="v1", prompt="p", expected_output="ok", side_effect_level="live-safe", assertions=[])
        push_case = EvalCase(
            id="p1",
            prompt="p",
            expected_output="ok",
            side_effect_level="local-only",
            assertions=[StructuredAssertion(type="no_push")],
        )
        assert _needs_remote_probe(static_case) is False
        assert _needs_remote_probe(local_case) is False
        assert _needs_remote_probe(live_case) is True
        assert _needs_remote_probe(push_case) is True
