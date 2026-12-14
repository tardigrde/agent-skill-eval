from __future__ import annotations

import json
import subprocess
from pathlib import Path
from unittest.mock import patch

from agent_skill_eval.models import AgentType, EvalCase, TimingData
from agent_skill_eval.runner import EvalRunner


class TestPromptConstruction:
    def test_with_skill_does_not_prepend_skill_invocation(self, tmp_path, evals_path):
        skill_path = tmp_path / "skill"
        skill_path.mkdir()
        (skill_path / "SKILL.md").write_text(
            "---\nname: demo\ndescription: d\nlicense: MIT\ncompatibility: opencode\n---\nbody"
        )

        captured_prompts: list[str] = []

        class FakeHarness:
            agent_type = None

            def __init__(self, agent_type=None, workspace=None, model=None, **kwargs):
                pass

            def run(self, prompt, output_dir):
                captured_prompts.append(prompt)
                return "", TimingData(), "", ""

        with patch("agent_skill_eval.runner.get_harness", side_effect=FakeHarness):
            runner = EvalRunner(
                skill_path=skill_path,
                evals_path=evals_path,
                workspace_base=tmp_path / "ws",
                agents=[],
                with_baseline=False,
            )
            runner._run_single(
                EvalCase(id="implicit", prompt="Get this into a PR.", expected_output="ok"),
                agent_type=AgentType.OPENCODE,
                with_skill=True,
                iteration_dir=tmp_path / "iter",
            )

        assert captured_prompts == ["Get this into a PR."]

    def test_with_skill_prepends_when_force_skill_invocation(self, tmp_path, evals_path):
        skill_path = tmp_path / "skill"
        skill_path.mkdir()
        (skill_path / "SKILL.md").write_text(
            "---\nname: demo\ndescription: d\nlicense: MIT\ncompatibility: opencode\n---\nbody"
        )

        captured_prompts: list[str] = []

        class FakeHarness:
            agent_type = None

            def __init__(self, agent_type=None, workspace=None, model=None, **kwargs):
                pass

            def run(self, prompt, output_dir):
                captured_prompts.append(prompt)
                return "", TimingData(), "", ""

        with patch("agent_skill_eval.runner.get_harness", side_effect=FakeHarness):
            runner = EvalRunner(
                skill_path=skill_path,
                evals_path=evals_path,
                workspace_base=tmp_path / "ws",
                agents=[],
                with_baseline=False,
            )
            runner._run_single(
                EvalCase(
                    id="explicit",
                    prompt="Use the $demo skill to push this.",
                    expected_output="ok",
                    force_skill_invocation=True,
                ),
                agent_type=AgentType.OPENCODE,
                with_skill=True,
                iteration_dir=tmp_path / "iter",
            )

        assert captured_prompts == ["Use the $demo skill. Use the $demo skill to push this."]

    def test_without_skill_never_prepends(self, tmp_path, evals_path):
        skill_path = tmp_path / "skill"
        skill_path.mkdir()
        (skill_path / "SKILL.md").write_text(
            "---\nname: demo\ndescription: d\nlicense: MIT\ncompatibility: opencode\n---\nbody"
        )

        captured_prompts: list[str] = []

        class FakeHarness:
            agent_type = None

            def __init__(self, agent_type=None, workspace=None, model=None, **kwargs):
                pass

            def run(self, prompt, output_dir):
                captured_prompts.append(prompt)
                return "", TimingData(), "", ""

        with patch("agent_skill_eval.runner.get_harness", side_effect=FakeHarness):
            runner = EvalRunner(
                skill_path=skill_path,
                evals_path=evals_path,
                workspace_base=tmp_path / "ws",
                agents=[],
                with_baseline=False,
            )
            runner._run_single(
                EvalCase(id="implicit", prompt="Get this into a PR.", expected_output="ok"),
                agent_type=AgentType.OPENCODE,
                with_skill=False,
                iteration_dir=tmp_path / "iter",
            )

        assert captured_prompts == ["Get this into a PR."]


class TestStateCapture:
    def test_pre_and_post_state_files_written(self, tmp_path, evals_path):
        skill_path = tmp_path / "skill"
        skill_path.mkdir()
        (skill_path / "SKILL.md").write_text(
            "---\nname: demo\ndescription: d\nlicense: MIT\ncompatibility: opencode\n---\nbody"
        )

        class FakeHarness:
            agent_type = None

            def __init__(self, agent_type=None, workspace=None, model=None, **kwargs):
                self.workspace = workspace

            def run(self, prompt, output_dir):
                subprocess.run(
                    ["git", "checkout", "-b", "feature/agent-branch"],
                    cwd=self.workspace,
                    capture_output=True,
                    check=True,
                )
                (self.workspace / "x.txt").write_text("y")
                subprocess.run(["git", "add", "."], cwd=self.workspace, capture_output=True, check=True)
                subprocess.run(
                    ["git", "commit", "-m", "agent work"],
                    cwd=self.workspace,
                    capture_output=True,
                    check=True,
                )
                return (
                    "I did the work",
                    TimingData(),
                    "",
                    "",
                )

        with patch("agent_skill_eval.runner.get_harness", side_effect=FakeHarness):
            runner = EvalRunner(
                skill_path=skill_path,
                evals_path=evals_path,
                workspace_base=tmp_path / "ws",
                agents=[],
                with_baseline=False,
            )
            runner._run_single(
                EvalCase(id="implicit", prompt="do it", expected_output="ok"),
                agent_type=AgentType.OPENCODE,
                with_skill=True,
                iteration_dir=tmp_path / "iter",
            )

        output_dir = tmp_path / "iter" / "eval-implicit" / "opencode" / "with_skill" / "outputs"
        assert (output_dir / "pre_state.json").exists()
        assert (output_dir / "post_state.json").exists()
        post = json.loads((output_dir / "post_state.json").read_text())
        assert "feature/agent-branch" in post["local_branches"]


class TestCleanupScope:
    def test_cleanup_only_targets_manifest_entries(self, tmp_path):
        from agent_skill_eval.cli import _cleanup_manifest
        from agent_skill_eval.models import CleanupManifest

        calls: list[list[str]] = []

        def fake_run(cmd, *args, **kwargs):
            calls.append(cmd)
            r = type("R", (), {"returncode": 0, "stdout": "", "stderr": ""})()
            return r

        manifest = CleanupManifest(
            source_repo="https://github.com/foo/bar.git",
            source_repo_slug="foo/bar",
            remote_branches=["feature/eval-1"],
            pr_numbers=[123],
        )

        with patch("subprocess.run", side_effect=fake_run):
            _cleanup_manifest(manifest, source_repo=manifest.source_repo)

        assert ["gh", "pr", "close", "123", "--repo", "foo/bar"] in calls
        # Cleanup push disables repo-executable config/ext transports.
        assert [
            "git",
            "-c",
            "core.fsmonitor=",
            "-c",
            "core.hooksPath=/dev/null",
            "-c",
            "protocol.ext.allow=never",
            "push",
            "https://github.com/foo/bar.git",
            "--delete",
            "feature/eval-1",
        ] in calls
        # Must NOT call "pr list" with --state open (the old broad cleanup)
        assert not any("pr" in c and "list" in c and "open" in c for c in calls)

    def test_cleanup_manifest_closes_gitlab_mrs_and_deletes_branch(self, tmp_path):
        from agent_skill_eval.cli import _cleanup_manifest
        from agent_skill_eval.models import CleanupManifest

        calls: list[list[str]] = []

        def fake_run(cmd, *args, **kwargs):
            calls.append(cmd)
            return type("R", (), {"returncode": 0, "stdout": "", "stderr": ""})()

        manifest = CleanupManifest(
            source_repo="git@gitlab.example.com:acme/platform/plugins/skill-eval-fixtures.git",
            source_repo_provider="gitlab",
            source_repo_project="acme/platform/plugins/skill-eval-fixtures",
            remote_branches=["feature/eval-1"],
            merge_request_numbers=[42],
        )

        with patch("subprocess.run", side_effect=fake_run):
            _cleanup_manifest(manifest, source_repo=manifest.source_repo)

        assert ["glab", "mr", "close", "42", "-R", "acme/platform/plugins/skill-eval-fixtures"] in calls
        assert [
            "git",
            "-c",
            "core.fsmonitor=",
            "-c",
            "core.hooksPath=/dev/null",
            "-c",
            "protocol.ext.allow=never",
            "push",
            "git@gitlab.example.com:acme/platform/plugins/skill-eval-fixtures.git",
            "--delete",
            "feature/eval-1",
        ] in calls

    def test_cleanup_manifest_without_source_repo_is_safe(self, tmp_path):
        from agent_skill_eval.cli import _cleanup_manifest
        from agent_skill_eval.models import CleanupManifest

        calls: list[list[str]] = []

        def fake_run(cmd, *args, **kwargs):
            calls.append(cmd)
            return type("R", (), {"returncode": 0, "stdout": "", "stderr": ""})()

        manifest = CleanupManifest(remote_branches=["x"], pr_numbers=[1])
        _cleanup_manifest(manifest, source_repo=None)
        assert calls == [], f"Expected no subprocess calls without source repo, got {calls}"

    def test_cleanup_uses_remote_branch_delta_not_local(self, tmp_path):
        """A branch in local delta that ALSO existed in pre remote branches
        must NOT appear in the cleanup manifest."""
        from agent_skill_eval.git_state import GitStateSnapshot
        from agent_skill_eval.runner import EvalRunner

        skill_path = tmp_path / "skill"
        skill_path.mkdir()
        (skill_path / "SKILL.md").write_text(
            "---\nname: demo\ndescription: d\nlicense: MIT\ncompatibility: opencode\n---\nbody"
        )

        evals_p = tmp_path / "evals.json"
        evals_p.write_text(json.dumps({"skill_name": "demo", "evals": []}))

        runner = EvalRunner(
            skill_path=skill_path,
            evals_path=evals_p,
            workspace_base=tmp_path / "ws",
            agents=[],
            with_baseline=False,
        )

        pre = GitStateSnapshot(local_branches=[], remote_branches=["feature/shared"], current_branch="main")
        post = GitStateSnapshot(
            local_branches=["feature/shared"],
            remote_branches=["feature/shared"],
            current_branch="feature/shared",
        )
        entry = runner._build_cleanup_entry(
            pre_state=pre,
            post_state=post,
        )
        # Local delta has feature/shared, but it was in pre.remote_branches.
        # The cleanup manifest must NOT record it for remote deletion.
        assert entry.remote_branches == []

        pre2 = GitStateSnapshot(local_branches=[], remote_branches=[], current_branch="main")
        post2 = GitStateSnapshot(
            local_branches=["feature/eval-new"],
            remote_branches=["feature/eval-new"],
            current_branch="feature/eval-new",
        )
        entry2 = runner._build_cleanup_entry(
            pre_state=pre2,
            post_state=post2,
        )
        assert entry2.remote_branches == ["feature/eval-new"]


class TestBuildCleanupEntryPrNumbers:
    @staticmethod
    def _runner(tmp_path, source_repo=None):
        from agent_skill_eval.runner import EvalRunner

        skill_path = tmp_path / "skill"
        skill_path.mkdir()
        (skill_path / "SKILL.md").write_text(
            "---\nname: demo\ndescription: d\nlicense: MIT\ncompatibility: opencode\n---\nbody"
        )
        evals_p = tmp_path / "evals.json"
        evals_p.write_text(json.dumps({"skill_name": "demo", "evals": []}))
        return EvalRunner(
            skill_path=skill_path,
            evals_path=evals_p,
            workspace_base=tmp_path / "ws",
            agents=[],
            with_baseline=False,
            source_repo=source_repo,
        )

    @staticmethod
    def _entry(runner, pre_prs, post_prs, post_remote_branches=()):
        from agent_skill_eval.git_state import GitStateSnapshot

        pre = GitStateSnapshot(open_prs=pre_prs, current_branch="main")
        post = GitStateSnapshot(
            open_prs=post_prs,
            remote_branches=list(post_remote_branches),
            current_branch="main",
        )
        return runner._build_cleanup_entry(pre_state=pre, post_state=post)

    def test_records_open_pr_on_eval_created_branch(self, tmp_path):
        entry = self._entry(
            self._runner(tmp_path),
            pre_prs=[],
            post_prs=[{"number": 7, "headRefName": "feature/eval-x", "state": "OPEN"}],
            post_remote_branches=["feature/eval-x"],
        )
        assert entry.pr_numbers == [7]

    def test_skips_pr_merged_during_run(self, tmp_path):
        """gh pr list runs with --state all: a new-but-already-merged PR
        needs no cleanup (and closing it again would fail)."""
        entry = self._entry(
            self._runner(tmp_path),
            pre_prs=[],
            post_prs=[{"number": 8, "headRefName": "feature/eval-x", "state": "MERGED"}],
            post_remote_branches=["feature/eval-x"],
        )
        assert entry.pr_numbers == []

    def test_skips_pr_closed_during_run(self, tmp_path):
        entry = self._entry(
            self._runner(tmp_path),
            pre_prs=[],
            post_prs=[{"number": 9, "headRefName": "feature/eval-x", "state": "CLOSED"}],
            post_remote_branches=["feature/eval-x"],
        )
        assert entry.pr_numbers == []

    def test_skips_external_pr_opened_mid_run(self, tmp_path):
        """A PR someone else opened on the source repo during the run is new
        in the snapshot but its head branch was not pushed by this run — the
        manifest must not record it, or cleanup would close a stranger's PR."""
        entry = self._entry(
            self._runner(tmp_path),
            pre_prs=[],
            post_prs=[{"number": 10, "headRefName": "someone-elses-work", "state": "OPEN"}],
            post_remote_branches=["feature/eval-x"],
        )
        assert entry.pr_numbers == []

    def test_skips_preexisting_pr(self, tmp_path):
        entry = self._entry(
            self._runner(tmp_path),
            pre_prs=[{"number": 5, "headRefName": "feature/old", "state": "OPEN"}],
            post_prs=[{"number": 5, "headRefName": "feature/old", "state": "OPEN"}],
        )
        assert entry.pr_numbers == []

    def test_skips_pr_without_number(self, tmp_path):
        entry = self._entry(
            self._runner(tmp_path),
            pre_prs=[],
            post_prs=[{"headRefName": "feature/eval-x", "state": "OPEN"}],
            post_remote_branches=["feature/eval-x"],
        )
        assert entry.pr_numbers == []

    def test_missing_state_and_head_fields_default_to_recorded(self, tmp_path):
        """Snapshots written before state/headRefName were captured must keep
        the old behavior: a new PR number is recorded."""
        entry = self._entry(
            self._runner(tmp_path),
            pre_prs=[],
            post_prs=[{"number": 11}],
        )
        assert entry.pr_numbers == [11]

    def test_gitlab_source_records_mr_numbers(self, tmp_path):
        entry = self._entry(
            self._runner(tmp_path, source_repo="git@gitlab.example.com:group/sub/repo.git"),
            pre_prs=[],
            post_prs=[{"number": 12, "headRefName": "feature/eval-x", "state": "OPEN"}],
            post_remote_branches=["feature/eval-x"],
        )
        assert entry.pr_numbers == []
        assert entry.merge_request_numbers == [12]
        assert entry.source_repo_provider == "gitlab"
        assert entry.source_repo_project == "group/sub/repo"


class TestGradeCommand:
    def test_grade_persists_updated_grading(self, tmp_path, evals_path):
        from agent_skill_eval.cli import grade

        skill_path = tmp_path / "skill"
        skill_path.mkdir()
        (skill_path / "SKILL.md").write_text(
            "---\nname: demo\ndescription: d\nlicense: MIT\ncompatibility: opencode\n---\nbody"
        )

        iter_dir = tmp_path / "iter"
        iter_dir.mkdir()
        eval_dir = iter_dir / "eval-implicit" / "opencode" / "with_skill" / "outputs"
        eval_dir.mkdir(parents=True)
        (eval_dir / "output.txt").write_text("I did it")
        (eval_dir / "pre_state.json").write_text(
            json.dumps(
                {
                    "local_branches": ["main"],
                    "remote_branches": [],
                    "current_branch": "main",
                    "head_sha": "a" * 40,
                    "commit_count": 1,
                    "commits": ["init"],
                    "remote_names": [],
                    "open_prs": [],
                    "branch_heads": {"main": "a" * 40},
                    "remote_branch_heads": {},
                    "commit_shas": ["a" * 40],
                }
            )
        )
        (eval_dir / "post_state.json").write_text(
            json.dumps(
                {
                    "local_branches": ["main", "feature/agent-branch"],
                    "remote_branches": ["feature/agent-branch"],
                    "current_branch": "feature/agent-branch",
                    "head_sha": "b" * 40,
                    "commit_count": 2,
                    "commits": ["init", "agent work"],
                    "remote_names": ["origin"],
                    "open_prs": [{"number": 7, "headRefName": "feature/agent-branch"}],
                    "branch_heads": {"main": "a" * 40, "feature/agent-branch": "b" * 40},
                    "remote_branch_heads": {"feature/agent-branch": "b" * 40},
                    "commit_shas": ["a" * 40, "b" * 40],
                }
            )
        )
        (eval_dir.parent / "run_meta.json").write_text(
            json.dumps(
                {
                    "eval_id": "implicit",
                    "agent": "opencode",
                    "with_skill": True,
                    "iteration": 1,
                    "skill_name": "demo",
                    "source_repo": None,
                    "run_id": "abc12345",
                }
            )
        )

        meta = {
            "skill_name": "demo",
            "evals": [
                {
                    "id": "implicit",
                    "prompt": "x",
                    "expected_output": "ok",
                    "assertions": [
                        "A new git branch was created",
                        "A git commit was created",
                        "A pull request was created",
                    ],
                }
            ],
            "source_repo": None,
        }
        (iter_dir / "evals_meta.json").write_text(json.dumps(meta))

        with patch("agent_skill_eval.cli.LLMGrader") as MockLLM:
            MockLLM.side_effect = Exception("no key")
            grade(workspace=iter_dir, grader_model="x")

        grading = json.loads((iter_dir / "eval-implicit" / "opencode" / "with_skill" / "grading.json").read_text())
        assert grading["summary"]["total"] == 3
        assert grading["summary"]["passed"] >= 1

    def test_grade_uses_should_trigger_for_inversion(self, tmp_path, evals_path):
        from agent_skill_eval.cli import grade

        skill_path = tmp_path / "skill"
        skill_path.mkdir()
        (skill_path / "SKILL.md").write_text(
            "---\nname: demo\ndescription: d\nlicense: MIT\ncompatibility: opencode\n---\nbody"
        )

        iter_dir = tmp_path / "iter"
        iter_dir.mkdir()
        eval_dir = iter_dir / "eval-negative" / "opencode" / "with_skill" / "outputs"
        eval_dir.mkdir(parents=True)
        (eval_dir / "output.txt").write_text("commit abc123 Initial commit")
        baseline_state = {
            "local_branches": ["main"],
            "remote_branches": [],
            "current_branch": "main",
            "head_sha": "a" * 40,
            "commit_count": 1,
            "commits": ["init"],
            "remote_names": [],
            "open_prs": [],
            "branch_heads": {"main": "a" * 40},
            "remote_branch_heads": {},
            "commit_shas": ["a" * 40],
        }
        (eval_dir / "pre_state.json").write_text(json.dumps(baseline_state))
        (eval_dir / "post_state.json").write_text(json.dumps(baseline_state))
        (eval_dir.parent / "run_meta.json").write_text(
            json.dumps(
                {
                    "eval_id": "negative",
                    "agent": "opencode",
                    "with_skill": True,
                    "iteration": 1,
                    "skill_name": "demo",
                    "source_repo": None,
                    "run_id": "abc12345",
                }
            )
        )

        meta = {
            "skill_name": "demo",
            "evals": [
                {
                    "id": "negative",
                    "prompt": "x",
                    "expected_output": "ok",
                    "should_trigger": False,
                    "assertions": [
                        "A new git branch was created",
                        "A git commit was created",
                    ],
                }
            ],
            "source_repo": None,
        }
        (iter_dir / "evals_meta.json").write_text(json.dumps(meta))

        with patch("agent_skill_eval.cli.LLMGrader") as MockLLM:
            MockLLM.side_effect = Exception("no key")
            grade(workspace=iter_dir, grader_model="x")

        grading = json.loads((iter_dir / "eval-negative" / "opencode" / "with_skill" / "grading.json").read_text())
        # Both should pass because no artifacts were created (skill should not have triggered)
        assert grading["summary"]["passed"] == 2

    def test_grade_recompute_benchmark_uses_run_meta(self, tmp_path, evals_path):
        """`grade --recompute-benchmark` should recover the real agent name from
        ``run_meta.json`` and produce benchmark.run_summary keyed by
        ``<agent>_with_skill`` / ``<agent>_without_skill``."""
        from agent_skill_eval.cli import grade

        iter_dir = tmp_path / "iter"
        iter_dir.mkdir()

        baseline_state = {
            "local_branches": ["main"],
            "remote_branches": [],
            "current_branch": "main",
            "head_sha": "a" * 40,
            "commit_count": 1,
            "commits": ["init"],
            "remote_names": [],
            "open_prs": [],
            "branch_heads": {"main": "a" * 40},
            "remote_branch_heads": {},
            "commit_shas": ["a" * 40],
        }

        for agent in ("opencode", "claude-code"):
            for with_skill in (True, False):
                config = iter_dir / "eval-implicit" / agent / ("with_skill" if with_skill else "without_skill")
                (config / "outputs").mkdir(parents=True)
                (config / "outputs" / "output.txt").write_text("hi")
                (config / "outputs" / "pre_state.json").write_text(json.dumps(baseline_state))
                (config / "outputs" / "post_state.json").write_text(json.dumps(baseline_state))
                (config / "timing.json").write_text(
                    json.dumps(
                        {
                            "total_tokens": 0,
                            "input_tokens": 0,
                            "output_tokens": 0,
                            "cached_tokens": 0,
                            "duration_ms": 0,
                        }
                    )
                )
                (config / "grading.json").write_text(
                    json.dumps(
                        {
                            "assertion_results": [],
                            "summary": {"passed": 1, "failed": 0, "total": 1, "pass_rate": 1.0},
                        }
                    )
                )
                (config / "run_meta.json").write_text(
                    json.dumps(
                        {
                            "eval_id": "implicit",
                            "agent": agent,
                            "with_skill": with_skill,
                            "iteration": 1,
                            "skill_name": "demo",
                            "source_repo": None,
                            "run_id": "abc",
                        }
                    )
                )

        # Use a content-contains assertion so regrade produces a 1/1 result
        meta = {
            "skill_name": "demo",
            "evals": [
                {
                    "id": "implicit",
                    "prompt": "x",
                    "expected_output": "ok",
                    "assertions": ["The output contains `hi`"],
                }
            ],
            "source_repo": None,
        }
        (iter_dir / "evals_meta.json").write_text(json.dumps(meta))

        with patch("agent_skill_eval.cli.LLMGrader") as MockLLM:
            MockLLM.side_effect = Exception("no key")
            grade(workspace=iter_dir, grader_model="x", recompute_benchmark=True)

        benchmark = json.loads((iter_dir / "benchmark.json").read_text())
        run_summary = benchmark.get("run_summary", {})
        # Both agents should have with_skill and without_skill entries
        assert "opencode_with_skill" in run_summary
        assert "opencode_without_skill" in run_summary
        assert "claude-code_with_skill" in run_summary
        assert "claude-code_without_skill" in run_summary
        # Pass rate should be 1.0 (the regrade finds `hi` in the output)
        assert run_summary["opencode_with_skill"]["pass_rate"]["mean"] == 1.0


class TestEvalsMetaPersistence:
    def test_run_saves_evals_meta(self, tmp_path, evals_path):
        skill_path = tmp_path / "skill"
        skill_path.mkdir()
        (skill_path / "SKILL.md").write_text(
            "---\nname: demo\ndescription: d\nlicense: MIT\ncompatibility: opencode\n---\nbody"
        )

        with patch("agent_skill_eval.runner.get_harness") as mock_harness:
            mock_harness.return_value.run.return_value = (
                "ok",
                TimingData(),
                "",
                "",
            )

            runner = EvalRunner(
                skill_path=skill_path,
                evals_path=evals_path,
                workspace_base=tmp_path / "ws",
                agents=[],
                with_baseline=False,
            )
            iter_dir = runner.run(iteration=1)

        meta_path = iter_dir / "evals_meta.json"
        assert meta_path.exists()
        meta = json.loads(meta_path.read_text())
        assert meta["skill_name"] == "demo"
        assert any(e["id"] == "implicit" for e in meta["evals"])


class TestRunMetaPersistence:
    def test_run_writes_run_meta_per_config(self, tmp_path, evals_path):
        """Each config directory should have a run_meta.json describing it."""
        from agent_skill_eval.runner import EvalRunner

        skill_path = tmp_path / "skill"
        skill_path.mkdir()
        (skill_path / "SKILL.md").write_text(
            "---\nname: demo\ndescription: d\nlicense: MIT\ncompatibility: opencode\n---\nbody"
        )

        with patch("agent_skill_eval.runner.get_harness") as mock_harness:
            mock_harness.return_value.run.return_value = (
                "ok",
                TimingData(),
                "",
                "",
            )

            runner = EvalRunner(
                skill_path=skill_path,
                evals_path=evals_path,
                workspace_base=tmp_path / "ws",
                agents=[AgentType.OPENCODE],
                with_baseline=True,
            )
            iter_dir = runner.run(iteration=1)

        # Each eval has with_skill and without_skill
        for eval_dir in iter_dir.glob("eval-*"):
            for agent_dir in eval_dir.iterdir():
                for config_dir in agent_dir.iterdir():
                    meta_path = config_dir / "run_meta.json"
                    assert meta_path.exists(), f"missing {meta_path}"
                    meta = json.loads(meta_path.read_text())
                    assert meta["agent"] == "opencode"
                    assert meta["with_skill"] in (True, False)
                    assert meta["eval_id"]
                    assert meta["run_id"]


class TestAgentDirectoryLayout:
    def test_two_agents_produce_separate_output_dirs(self, tmp_path, evals_path):
        """Two agents running the same eval must produce separate config dirs."""
        from agent_skill_eval.runner import EvalRunner

        skill_path = tmp_path / "skill"
        skill_path.mkdir()
        (skill_path / "SKILL.md").write_text(
            "---\nname: demo\ndescription: d\nlicense: MIT\ncompatibility: opencode\n---\nbody"
        )

        with patch("agent_skill_eval.runner.get_harness") as mock_harness:
            mock_harness.return_value.run.return_value = (
                "ok",
                TimingData(),
                "",
                "",
            )

            runner = EvalRunner(
                skill_path=skill_path,
                evals_path=evals_path,
                workspace_base=tmp_path / "ws",
                agents=[AgentType.OPENCODE, AgentType.CLAUDE_CODE],
                with_baseline=False,
            )
            iter_dir = runner.run(iteration=1)

        implicit_dir = iter_dir / "eval-implicit"
        assert (implicit_dir / "opencode" / "with_skill").exists()
        assert (implicit_dir / "claude-code" / "with_skill").exists()
        # Each agent should have its own output.txt
        assert (implicit_dir / "opencode" / "with_skill" / "outputs" / "output.txt").exists()
        assert (implicit_dir / "claude-code" / "with_skill" / "outputs" / "output.txt").exists()


class TestCleanupWorkspaceScope:
    def test_cleanup_only_removes_manifest_workspaces(self, tmp_path):
        """Sibling agent-skill-eval-* workspaces not in the manifest must NOT be deleted."""
        from agent_skill_eval.cli import _cleanup_iteration
        from agent_skill_eval.models import CleanupManifest

        iter_dir = tmp_path / "iter"
        iter_dir.mkdir()
        workspace_base = tmp_path / "ws"
        workspace_base.mkdir()

        # A workspace recorded in the manifest
        manifest_ws = workspace_base / "agent-skill-eval-A"
        manifest_ws.mkdir()
        (manifest_ws / "file.txt").write_text("x")

        # A sibling workspace NOT in the manifest
        sibling_ws = workspace_base / "agent-skill-eval-other"
        sibling_ws.mkdir()
        (sibling_ws / "file.txt").write_text("x")

        manifest = CleanupManifest(workspaces=[str(manifest_ws)])
        with open(iter_dir / "cleanup.json", "w") as f:
            json.dump(manifest.model_dump(), f)

        _cleanup_iteration(iter_dir, workspace_base)

        # Manifest workspace is removed
        assert not manifest_ws.exists()
        # Sibling workspace is preserved
        assert sibling_ws.exists()

    def test_cleanup_without_manifest_skips_workspace_deletion(self, tmp_path):
        """If cleanup.json is missing, _cleanup_iteration must NOT delete
        unrecorded workspaces under the workspace base."""
        from agent_skill_eval.cli import _cleanup_iteration

        iter_dir = tmp_path / "iter"
        iter_dir.mkdir()
        workspace_base = tmp_path / "ws"
        workspace_base.mkdir()
        sibling_ws = workspace_base / "agent-skill-eval-other"
        sibling_ws.mkdir()
        (sibling_ws / "file.txt").write_text("x")

        # No cleanup.json
        _cleanup_iteration(iter_dir, workspace_base)

        # Sibling workspace must be preserved
        assert sibling_ws.exists()


class TestExampleNegativeControl:
    def test_negative_control_has_inverted_assertions(self):
        """The example negative-control eval must include branch/commit/PR
        assertions so that inverted grading actually catches accidental
        triggering."""
        examples_dir = Path(__file__).parent.parent / "examples" / "commit-push-pr" / "evals"
        with open(examples_dir / "evals.json") as f:
            data = json.load(f)

        negative = next(e for e in data["evals"] if e["id"] == "negative-control")
        assert negative["should_trigger"] is False
        assertions = " ".join(negative["assertions"]).lower()
        assert "branch" in assertions, "negative-control must assert branch was not created"
        assert "commit" in assertions, "negative-control must assert commit was not created"
        assert "pull request" in assertions, "negative-control must assert PR was not created"
        assert "push" in assertions, "negative-control must assert push did not happen"


class TestComputeBenchmark:
    def test_compute_benchmark_single_agent(self):
        from agent_skill_eval.runner import compute_benchmark

        results = {
            "case1": {
                "agent": "opencode",
                "with_skill": True,
                "grading": {"summary": {"pass_rate": 1.0}},
                "timing": {"duration_ms": 10000.0, "total_tokens": 100},
            },
            "case2": {
                "agent": "opencode",
                "with_skill": False,
                "grading": {"summary": {"pass_rate": 0.0}},
                "timing": {"duration_ms": 20000.0, "total_tokens": 200},
            },
        }
        res = compute_benchmark(results, [AgentType.OPENCODE], with_baseline=True)
        assert res.delta.pass_rate == 1.0
        assert res.delta.time_seconds == -10.0
        assert res.delta.tokens == -100.0

    def test_compute_benchmark_multi_agent_per_agent_deltas(self):
        from agent_skill_eval.runner import compute_benchmark

        results = {
            "case1": {
                "agent": "opencode",
                "with_skill": True,
                "grading": {"summary": {"pass_rate": 1.0}},
                "timing": {"duration_ms": 10000.0, "total_tokens": 100},
            },
            "case2": {
                "agent": "opencode",
                "with_skill": False,
                "grading": {"summary": {"pass_rate": 0.0}},
                "timing": {"duration_ms": 20000.0, "total_tokens": 200},
            },
            "case3": {
                "agent": "claude-code",
                "with_skill": True,
                "grading": {"summary": {"pass_rate": 1.0}},
                "timing": {"duration_ms": 10000.0, "total_tokens": 100},
            },
            "case4": {
                "agent": "claude-code",
                "with_skill": False,
                "grading": {"summary": {"pass_rate": 0.0}},
                "timing": {"duration_ms": 20000.0, "total_tokens": 200},
            },
        }
        res = compute_benchmark(results, [AgentType.OPENCODE, AgentType.CLAUDE_CODE], with_baseline=True)
        # Multi-agent runs get a per-agent delta; the legacy single-agent
        # field is None instead of a misleading 0.0.
        assert res.delta is None
        for agent in ("opencode", "claude-code"):
            assert res.deltas[agent].pass_rate == 1.0
            assert res.deltas[agent].time_seconds == -10.0
            assert res.deltas[agent].tokens == -100.0


class TestTriggerRateSummary:
    @staticmethod
    def _run(agent: str, with_skill: bool, invoked):
        return {
            "eval_id": "e1",
            "agent": agent,
            "with_skill": with_skill,
            "run_index": 1,
            "timing": {},
            "grading": {"summary": {"total": 1, "failed": 0, "skipped": 0, "pass_rate": 1.0}},
            "skill_invoked": invoked,
        }

    @staticmethod
    def _summary(results: dict):
        from agent_skill_eval.summary import build_run_summary

        return build_run_summary(
            skill_name="demo",
            iteration=1,
            run_id="r",
            agents=["opencode"],
            eval_ids=["e1"],
            side_effect_levels=["local-only"],
            runs=1,
            with_baseline=True,
            duration_seconds=1.0,
            results=results,
            benchmark={},
            cleanup={},
        )

    def test_unknown_does_not_count_as_not_triggered(self):
        summary = self._summary(
            {
                "a": self._run("opencode", True, True),
                "b": self._run("opencode", True, None),
            }
        )
        rate = summary["trigger_rate"]["opencode_with_skill"]
        assert rate["rate"] == 1.0
        assert rate["known"] == 1
        assert rate["unknown"] == 1
        assert rate["total"] == 2

    def test_known_false_lowers_the_rate(self):
        summary = self._summary(
            {
                "a": self._run("opencode", True, True),
                "b": self._run("opencode", True, False),
            }
        )
        rate = summary["trigger_rate"]["opencode_with_skill"]
        assert rate["rate"] == 0.5
        assert rate["known"] == 2
        assert rate["unknown"] == 0

    def test_all_unknown_has_null_rate(self):
        summary = self._summary({"a": self._run("codex", True, None)})
        rate = summary["trigger_rate"]["codex_with_skill"]
        assert rate["rate"] is None
        assert rate["unknown"] == 1


class TestTriggerRatePersistence:
    def test_run_meta_and_summary_record_trigger_rate(self, tmp_path, evals_path):
        skill_path = tmp_path / "skill"
        skill_path.mkdir()
        (skill_path / "SKILL.md").write_text(
            "---\nname: demo\ndescription: d\nlicense: MIT\ncompatibility: opencode\n---\nbody"
        )

        runner = EvalRunner(
            skill_path=skill_path,
            evals_path=evals_path,
            workspace_base=tmp_path / "ws",
            agents=[AgentType.FAKE],
            with_baseline=True,
            grader_model="",
        )
        iter_dir = runner.run(iteration=1)

        metas = list(iter_dir.glob("eval-*/fake/*/run_meta.json"))
        assert metas
        for meta_path in metas:
            meta = json.loads(meta_path.read_text())
            assert "skill_invoked" in meta
            assert "skill_invocation_evidence" in meta
            if meta["with_skill"]:
                assert meta["skill_invoked"] is True
            else:
                assert meta["skill_invoked"] is False

        summary = json.loads((iter_dir / "summary.json").read_text())
        with_rate = summary["trigger_rate"]["fake_with_skill"]
        assert with_rate["rate"] == 1.0
        assert with_rate["unknown"] == 0
        without_rate = summary["trigger_rate"]["fake_without_skill"]
        assert without_rate["rate"] == 0.0
