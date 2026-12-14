"""Phase 4 acceptance tests: atomic writes, markers, scoped resume, iteration safety."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from agent_skill_eval.atomic import write_json_atomic, write_text_atomic
from agent_skill_eval.cli import app


class TestAtomicWrites:
    def test_replace_and_no_temp_leftovers(self, tmp_path):
        dest = tmp_path / "sub" / "data.json"
        write_json_atomic(dest, {"a": 1})
        assert json.loads(dest.read_text()) == {"a": 1}
        write_json_atomic(dest, {"a": 2})
        assert json.loads(dest.read_text()) == {"a": 2}
        write_text_atomic(tmp_path / "x.txt", "hello")
        assert (tmp_path / "x.txt").read_text() == "hello"
        leftovers = [p for p in tmp_path.rglob("*") if p.name.startswith(".tmp-")]
        assert leftovers == []


def _make_suite(tmp_path: Path, *, side_effect_level="local-only") -> tuple[Path, Path]:
    skill = tmp_path / "demo-skill"
    skill.mkdir(exist_ok=True)
    (skill / "SKILL.md").write_text("---\nname: demo-skill\ndescription: demo\n---\n\nBody.\n")
    evals_dir = tmp_path / "evals"
    evals_dir.mkdir(exist_ok=True)
    evals = evals_dir / "evals.json"
    evals.write_text(
        json.dumps(
            {
                "skill_name": "demo-skill",
                "evals": [
                    {
                        "id": "case-1",
                        "prompt": "fake-create-file: created.txt",
                        "expected_output": "created",
                        "side_effect_level": side_effect_level,
                        "assertions": [
                            {
                                "type": "file_contains",
                                "path": "created.txt",
                                "contains": "created by fake harness",
                                "text": "created.txt was created",
                            }
                        ],
                    }
                ],
            }
        )
    )
    return skill, evals


def _run_args(skill, evals, out, *extra):
    return [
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
        "--agent-model",
        "fake=some-model",
        *extra,
    ]


class TestResumeAndSafety:
    def test_completion_marker_written(self, tmp_path):
        skill, evals = _make_suite(tmp_path)
        out = tmp_path / "out"
        result = CliRunner().invoke(app, _run_args(skill, evals, out))
        assert result.exit_code == 0, result.output
        markers = list(out.rglob(".complete.json"))
        assert markers
        marker = json.loads(markers[0].read_text())
        assert marker["eval_id"] == "case-1"
        assert marker["model"] == "some-model"
        assert marker["eval_case_hash"]

    def test_resume_skips_completed_runs(self, tmp_path):
        skill, evals = _make_suite(tmp_path)
        out = tmp_path / "out"
        first = CliRunner().invoke(app, _run_args(skill, evals, out))
        assert first.exit_code == 0, first.output
        trajectory = next(out.rglob("trajectory.json"))
        first_events = json.loads(trajectory.read_text())
        first_ws = [e for e in first_events if e["event"] == "workspace_created"][0]["path"]

        second = CliRunner().invoke(app, _run_args(skill, evals, out, "--resume"))
        assert second.exit_code == 0, second.output
        assert "resumed" in second.output
        # Trajectory untouched: no new workspace was created.
        second_events = json.loads(trajectory.read_text())
        second_ws = [e for e in second_events if e["event"] == "workspace_created"]
        assert len(second_ws) == 1 and second_ws[0]["path"] == first_ws

    def test_resume_refuses_skip_when_model_unknown(self, tmp_path):
        skill, evals = _make_suite(tmp_path)
        out = tmp_path / "out"
        args = [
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
        ]
        first = CliRunner().invoke(app, args)
        assert first.exit_code == 0, first.output
        trajectory = next(out.rglob("trajectory.json"))
        first_ws = [e for e in json.loads(trajectory.read_text()) if e["event"] == "workspace_created"][0]["path"]

        second = CliRunner().invoke(app, [*args, "--resume"])
        assert second.exit_code == 0, second.output
        # model=None in the marker: skipping refused, run re-executed.
        second_ws = [e for e in json.loads(trajectory.read_text()) if e["event"] == "workspace_created"]
        assert second_ws and second_ws[0]["path"] != first_ws

    def test_live_level_never_skipped_on_resume(self, tmp_path):
        skill, evals = _make_suite(tmp_path, side_effect_level="live-safe")
        out = tmp_path / "out"
        first = CliRunner().invoke(app, _run_args(skill, evals, out))
        assert first.exit_code == 0, first.output
        trajectory = next(out.rglob("trajectory.json"))
        first_ws = [e for e in json.loads(trajectory.read_text()) if e["event"] == "workspace_created"][0]["path"]

        second = CliRunner().invoke(app, _run_args(skill, evals, out, "--resume"))
        assert second.exit_code == 0, second.output
        second_ws = [e for e in json.loads(trajectory.read_text()) if e["event"] == "workspace_created"]
        assert second_ws and second_ws[0]["path"] != first_ws

    def test_fixture_content_change_busts_resume_fingerprint(self, tmp_path):
        skill, _ = _make_suite(tmp_path)
        evals_dir = tmp_path / "evals"
        (evals_dir / "files").mkdir(exist_ok=True)
        fixture = evals_dir / "files" / "input.txt"
        fixture.write_text("alpha\n")
        evals = evals_dir / "evals.json"
        evals.write_text(
            json.dumps(
                {
                    "skill_name": "demo-skill",
                    "evals": [
                        {
                            "id": "fx-case",
                            "prompt": "fake-create-file: created.txt",
                            "expected_output": "created",
                            "files": ["files/input.txt"],
                            "assertions": [
                                {
                                    "type": "file_contains",
                                    "path": "input.txt",
                                    "contains": "alpha",
                                    "text": "input contains alpha",
                                }
                            ],
                        }
                    ],
                }
            )
        )
        out = tmp_path / "out"
        first = CliRunner().invoke(app, _run_args(skill, evals, out))
        assert first.exit_code == 0, first.output
        trajectory = next(out.rglob("trajectory.json"))
        first_ws = [e for e in json.loads(trajectory.read_text()) if e["event"] == "workspace_created"][0]["path"]

        fixture.write_text("beta\n")
        second = CliRunner().invoke(app, _run_args(skill, evals, out, "--resume"))
        assert second.exit_code == 0, second.output
        second_ws = [e for e in json.loads(trajectory.read_text()) if e["event"] == "workspace_created"]
        # Fixture content changed under an unchanged evals.json: the run
        # must re-execute, not be skipped by the stale marker.
        assert second_ws and second_ws[0]["path"] != first_ws

    def test_grader_change_busts_resume_fingerprint(self, tmp_path):
        skill, evals = _make_suite(tmp_path)
        out = tmp_path / "out"
        first = CliRunner().invoke(app, _run_args(skill, evals, out))
        assert first.exit_code == 0, first.output
        trajectory = next(out.rglob("trajectory.json"))
        first_ws = [e for e in json.loads(trajectory.read_text()) if e["event"] == "workspace_created"][0]["path"]

        args = _run_args(skill, evals, out, "--resume")
        args[args.index("--grader-model") + 1] = "some-other-model"
        second = CliRunner().invoke(app, args)
        assert second.exit_code == 0, second.output
        second_ws = [e for e in json.loads(trajectory.read_text()) if e["event"] == "workspace_created"]
        assert second_ws and second_ws[0]["path"] != first_ws

    def test_existing_iteration_refused_without_resume_or_force(self, tmp_path):
        skill, evals = _make_suite(tmp_path)
        out = tmp_path / "out"
        first = CliRunner().invoke(app, _run_args(skill, evals, out))
        assert first.exit_code == 0, first.output

        second = CliRunner().invoke(app, _run_args(skill, evals, out))
        assert second.exit_code == 1, second.output
        assert "--resume" in second.output

        forced = CliRunner().invoke(app, _run_args(skill, evals, out, "--force"))
        assert forced.exit_code == 0, forced.output
