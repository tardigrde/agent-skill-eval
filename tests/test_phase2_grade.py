"""Phase 2 consumption acceptance tests (plan.md items 16-18)."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from agent_skill_eval.cli import app
from agent_skill_eval.graders import DeterministicGrader
from agent_skill_eval.models import GitStateSnapshot, StructuredAssertion


def _snapshot(tmp_path: Path, *, files=None, skipped=None, pre=None, post=None):
    snap_dir = tmp_path / "snapshot"
    (snap_dir / "files").mkdir(parents=True, exist_ok=True)
    for rel, content in (files or {}).items():
        target = snap_dir / "files" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
    manifest = {
        "schema_version": 1,
        "files": [
            {"path": rel, "sha256": "x", "size": len(content), "redacted": False}
            for rel, content in (files or {}).items()
        ],
        "skipped": skipped or [],
    }
    return {
        "manifest": manifest,
        "listing": {"pre": pre or [], "post": post or [], "pre_truncated": False, "post_truncated": False},
        "dir": snap_dir,
    }


def _entry(path, sha="abc", size=3):
    return {"path": path, "type": "file", "size": size, "sha256": sha, "mode": 420}


class TestJudgeStateDiff:
    def test_snapshot_judge_prompt_includes_state_diff(self, tmp_path):
        from types import SimpleNamespace

        from agent_skill_eval.graders import LLMGrader

        snap = _snapshot(tmp_path, files={"out.txt": "hello"})
        pre = GitStateSnapshot(current_branch="main", head_sha="aaa")
        post = GitStateSnapshot(
            current_branch="feature/x",
            head_sha="bbb",
            local_branches=["main", "feature/x"],
            commits=["bbb subject"],
            commit_shas=["bbb"],
            changed_files=["out.txt"],
        )
        (tmp_path / "pre_state.json").write_text(pre.model_dump_json())
        (tmp_path / "post_state.json").write_text(post.model_dump_json())
        captured = {}

        class FakeCompletions:
            def create(self, **kwargs):
                captured.update(kwargs)
                return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='{"results": []}'))])

        grader = LLMGrader(model="m", base_url="https://openrouter.ai/api/v1")
        grader._client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
        grader.grade(["something happened"], "out", tmp_path, "expected", snapshot=snap)
        prompt = captured["messages"][1]["content"]
        assert "Recorded state diff" in prompt
        assert "feature/x" in prompt
        assert "out.txt" in prompt


class TestSnapshotStructured:
    def test_file_contains_from_snapshot(self, tmp_path):
        snap = _snapshot(tmp_path, files={"out.txt": "hello world"})
        grader = DeterministicGrader(snapshot=snap)
        [result] = grader.grade(
            [StructuredAssertion(type="file_contains", path="out.txt", contains="world", text="t")],
            tmp_path,
            "",
        )
        assert result.passed and result.evidence_source == "snapshot"

    def test_missing_evidence_skipped_never_failed(self, tmp_path):
        snap = _snapshot(tmp_path, skipped=[{"path": "big.txt", "reason": "too_large"}])
        grader = DeterministicGrader(snapshot=snap)
        [result] = grader.grade(
            [StructuredAssertion(type="file_contains", path="big.txt", contains="x", text="t")],
            tmp_path,
            "",
        )
        assert result.skipped and not result.passed
        assert result.evidence_source == "snapshot"
        assert "too_large" in result.evidence

    def test_file_unchanged_from_listings(self, tmp_path):
        entries = [_entry("data.txt", sha="same")]
        snap = _snapshot(tmp_path, pre=entries, post=list(entries))
        grader = DeterministicGrader(snapshot=snap)
        [result] = grader.grade([StructuredAssertion(type="file_unchanged", path="data.txt", text="t")], tmp_path, "")
        assert result.passed and result.evidence_source == "snapshot"

        changed = _snapshot(tmp_path / "b", pre=entries, post=[_entry("data.txt", sha="diff")])
        [result2] = DeterministicGrader(snapshot=changed).grade(
            [StructuredAssertion(type="file_unchanged", path="data.txt", text="t")], tmp_path, ""
        )
        assert not result2.passed and not result2.skipped

    def test_git_clean_compares_recorded_porcelain(self, tmp_path):
        dirty = GitStateSnapshot(status_porcelain=[" M file.txt"])
        snap = _snapshot(tmp_path)
        grader = DeterministicGrader(pre_state=dirty, post_state=dirty, snapshot=snap)
        [result] = grader.grade([StructuredAssertion(type="git_clean", text="t")], tmp_path, "")
        assert result.passed and result.evidence_source == "git-state"

        moved = GitStateSnapshot(status_porcelain=[" M other.txt"])
        [result2] = DeterministicGrader(pre_state=dirty, post_state=moved, snapshot=snap).grade(
            [StructuredAssertion(type="git_clean", text="t")], tmp_path, ""
        )
        assert not result2.passed

    def test_git_prose_missing_states_skipped(self, tmp_path):
        snap = _snapshot(tmp_path)
        grader = DeterministicGrader(snapshot=snap)
        [result] = grader.grade(["A new git branch was created"], tmp_path, "")
        assert result.skipped and result.evidence_source == "git-state"

    def test_command_not_ran_no_logs_skipped(self, tmp_path):
        snap = _snapshot(tmp_path)
        [result] = DeterministicGrader(snapshot=snap).grade(
            [StructuredAssertion(type="command_not_ran", command="git", text="t")], tmp_path, ""
        )
        assert result.skipped

    def test_json_path_not_exists_on_deleted_file_passes(self, tmp_path):
        snap = _snapshot(tmp_path, pre=[_entry("gone.json")], post=[])
        snap["listing"]["post"] = []
        [result] = DeterministicGrader(snapshot=snap).grade(
            [StructuredAssertion(type="json_path_not_exists", path="gone.json", json_path="x", text="t")],
            tmp_path,
            "",
        )
        assert result.passed

    def test_valid_json_skipped_when_json_skipped_at_capture(self, tmp_path):
        snap = _snapshot(tmp_path, skipped=[{"path": "big.json", "reason": "too_large"}])
        [result] = DeterministicGrader(snapshot=snap).grade(["The output is valid JSON"], tmp_path, "not json")
        assert result.skipped

    def test_file_exists_from_listing_even_when_content_skipped(self, tmp_path):
        snap = _snapshot(
            tmp_path,
            skipped=[{"path": "big.txt", "reason": "too_large"}],
            post=[_entry("big.txt")],
            pre=[_entry("big.txt")],
        )
        [result] = DeterministicGrader(snapshot=snap).grade(
            [StructuredAssertion(type="file_exists", path="big.txt", text="t")], tmp_path, ""
        )
        assert result.passed and result.evidence_source == "snapshot"


def _make_suite(tmp_path: Path) -> tuple[Path, Path]:
    skill = tmp_path / "demo-skill"
    skill.mkdir()
    (skill / "SKILL.md").write_text("---\nname: demo-skill\ndescription: demo\n---\n\nBody.\n")
    evals_dir = tmp_path / "evals"
    (evals_dir / "files").mkdir(parents=True)
    (evals_dir / "files" / "data.txt").write_text("hello fixture\n")
    evals = evals_dir / "evals.json"
    evals.write_text(
        json.dumps(
            {
                "skill_name": "demo-skill",
                "evals": [
                    {
                        "id": "snap-case",
                        "prompt": "fake-create-file: created.txt",
                        "expected_output": "created",
                        "files": ["files/data.txt"],
                        "assertions": [
                            {
                                "type": "file_contains",
                                "path": "created.txt",
                                "contains": "created by fake harness",
                                "text": "created.txt was created by the fake harness",
                            },
                            {
                                "type": "file_unchanged",
                                "path": "data.txt",
                                "text": "data.txt was not modified",
                            },
                        ],
                    }
                ],
            }
        )
    )
    return skill, evals


class TestGradeEndToEnd:
    def _run_fake(self, tmp_path):
        skill, evals = _make_suite(tmp_path)
        out = tmp_path / "out"
        result = CliRunner().invoke(
            app,
            [
                "run",
                "--skill",
                str(skill),
                "--evals",
                str(evals),
                "--agent",
                "fake",
                "--grader-model",
                "",
                "--workspace",
                str(out),
            ],
        )
        assert result.exit_code == 0, result.output
        iter_dir = next(out.rglob("iteration-1"))
        return iter_dir

    def test_grade_from_snapshot_after_workspace_deleted(self, tmp_path):
        iter_dir = self._run_fake(tmp_path)
        grading_path = next(iter_dir.rglob("grading.json"))
        original = json.loads(grading_path.read_text())
        assert original["summary"]["pass_rate"] == 1.0

        result = CliRunner().invoke(app, ["grade", "--workspace", str(iter_dir), "--grader-model", ""])
        assert result.exit_code == 0, result.output
        regraded = json.loads(grading_path.read_text())
        assert regraded["summary"]["pass_rate"] == 1.0
        sources = {r["evidence_source"] for r in regraded["assertion_results"]}
        assert sources == {"snapshot"}
        # Original verdicts preserved on first regrade.
        preserved = json.loads((grading_path.parent / "grading.original.json").read_text())
        assert preserved["summary"]["pass_rate"] == 1.0

    def test_grade_flip_reports_changed_assertion(self, tmp_path):
        iter_dir = self._run_fake(tmp_path)
        config_dir = next(iter_dir.rglob("snapshot/manifest.json")).parent.parent
        created = config_dir / "snapshot" / "files" / "created.txt"
        created.write_text("something else entirely\n")

        result = CliRunner().invoke(app, ["grade", "--workspace", str(iter_dir), "--grader-model", ""])
        assert result.exit_code == 0, result.output
        assert "changed:" in result.output
        regraded = json.loads((config_dir / "grading.json").read_text())
        assert regraded["summary"]["passed"] == 1  # only file_unchanged still passes

    def test_grade_recorded_grader_defaults(self, tmp_path):
        # Run recorded --grader-model '' (disabled). Grade with NO grader
        # flags must reuse the recorded disabled grader, not env/defaults.
        iter_dir = self._run_fake(tmp_path)
        result = CliRunner().invoke(app, ["grade", "--workspace", str(iter_dir)])
        assert result.exit_code == 0, result.output
        grading_path = next(iter_dir.rglob("grading.json"))
        assert json.loads(grading_path.read_text())["summary"]["pass_rate"] == 1.0
