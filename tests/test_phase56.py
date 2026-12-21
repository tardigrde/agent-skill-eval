"""Phase 5/6 acceptance tests: registry, stamps, discovery, distribution gates."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from agent_skill_eval.cli import _skill_eval_pairs, app
from agent_skill_eval.harbor.export import HARBOR_FIELD_CLASSIFICATION, export_suite
from agent_skill_eval.models import EvalCase
from agent_skill_eval.summary import build_run_summary


class TestFieldRegistry:
    def test_registry_covers_every_evalcase_field(self):
        assert set(HARBOR_FIELD_CLASSIFICATION) == set(EvalCase.model_fields)

    def test_uncommitted_files_supported_in_export(self, tmp_path):
        skill = tmp_path / "demo"
        skill.mkdir()
        (skill / "SKILL.md").write_text("---\nname: demo\ndescription: demo\n---\n\nBody.\n")
        evals_dir = tmp_path / "evals"
        (evals_dir / "files").mkdir(parents=True)
        (evals_dir / "files" / "a.txt").write_text("a")
        evals = evals_dir / "evals.json"
        evals.write_text(
            json.dumps(
                {
                    "skill_name": "demo",
                    "evals": [
                        {
                            "id": "c1",
                            "prompt": "p",
                            "expected_output": "o",
                            "uncommitted_files": ["files/a.txt"],
                            "assertions": ["The output is not empty"],
                        }
                    ],
                }
            )
        )
        out = tmp_path / "out"
        manifest = export_suite(evals_path=evals, skill_path=skill, out_dir=out)
        assert len(manifest.tasks) == 1
        task_name = next(iter(manifest.tasks))
        dockerfile = (out / "tasks" / task_name / "environment" / "Dockerfile").read_text()
        assert "COPY uncommitted/ /app/" in dockerfile
        assert (out / "tasks" / task_name / "environment" / "uncommitted" / "a.txt").is_file()
        baseline = json.loads((out / "tasks" / task_name / "tests" / "baseline.json").read_text())
        assert [f["path"] for f in baseline["initial_worktree"]] == ["a.txt"]


class TestStageFilesSupported:
    def test_stage_files_requires_uncommitted_files_and_exports_git_add(self, tmp_path):
        skill = tmp_path / "demo"
        skill.mkdir()
        (skill / "SKILL.md").write_text("---\nname: demo\ndescription: demo\n---\n\nBody.\n")
        evals_dir = tmp_path / "evals"
        (evals_dir / "files").mkdir(parents=True)
        (evals_dir / "files" / "a.txt").write_text("a")
        evals = evals_dir / "evals.json"
        evals.write_text(
            json.dumps(
                {
                    "skill_name": "demo",
                    "evals": [
                        {
                            "id": "c1",
                            "prompt": "p",
                            "expected_output": "o",
                            "uncommitted_files": ["files/a.txt"],
                            "stage_files": True,
                            "assertions": ["The output is not empty"],
                        }
                    ],
                }
            )
        )
        out = tmp_path / "out"
        manifest = export_suite(evals_path=evals, skill_path=skill, out_dir=out)
        task_name = next(iter(manifest.tasks))
        dockerfile = (out / "tasks" / task_name / "environment" / "Dockerfile").read_text()
        assert "COPY uncommitted/ /app/" in dockerfile
        assert "RUN git -C /app add -A" in dockerfile
        baseline = json.loads((out / "tasks" / task_name / "tests" / "baseline.json").read_text())
        assert baseline["initial_staged"] == ["a.txt"]
        assert HARBOR_FIELD_CLASSIFICATION["stage_files"] == "supported"
        assert HARBOR_FIELD_CLASSIFICATION["uncommitted_files"] == "supported"
        assert HARBOR_FIELD_CLASSIFICATION["verifier_files"] == "supported"
        assert HARBOR_FIELD_CLASSIFICATION["side_effect_contract"] == "supported"


class TestSchemaStamps:
    def test_summary_stamped(self):
        summary = build_run_summary(
            skill_name="demo",
            iteration=1,
            run_id="r",
            agents=["fake"],
            eval_ids=[],
            side_effect_levels=[],
            runs=1,
            with_baseline=True,
            duration_seconds=0.0,
            results={},
            benchmark={},
            cleanup={},
        )
        assert summary["schema_version"] == 1


def _write_skill(skill_dir: Path, name: str) -> None:
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_text(f"---\nname: {name}\ndescription: demo\n---\n\nBody.\n")


class TestOwnLayoutDiscovery:
    def test_split_layout_pairs_by_skill_name(self, tmp_path):
        _write_skill(tmp_path / "skills" / "demo-skill", "demo-skill")
        evals_dir = tmp_path / "examples" / "demo-skill" / "evals"
        evals_dir.mkdir(parents=True)
        (evals_dir / "evals.json").write_text(json.dumps({"skill_name": "demo-skill", "evals": []}))
        suites = sorted(tmp_path.rglob("evals.json"))
        skills = sorted(tmp_path.rglob("SKILL.md"))
        pairs = _skill_eval_pairs(tmp_path, suites, skills)
        paired = [p for p in pairs if p["status"] == "paired"]
        assert len(paired) == 1
        assert paired[0]["skill_dir"] == "skills/demo-skill"
        # The matched skill must not also appear as missing-evals.
        assert not any(p["status"] == "missing-evals" for p in pairs)

    def test_ambiguous_skill_name_is_problem(self, tmp_path):
        _write_skill(tmp_path / "a" / "one", "demo-skill")
        _write_skill(tmp_path / "b" / "two", "demo-skill")
        evals_dir = tmp_path / "examples" / "demo" / "evals"
        evals_dir.mkdir(parents=True)
        (evals_dir / "evals.json").write_text(json.dumps({"skill_name": "demo-skill", "evals": []}))
        suites = sorted(tmp_path.rglob("evals.json"))
        skills = sorted(tmp_path.rglob("SKILL.md"))
        pairs = _skill_eval_pairs(tmp_path, suites, skills)
        ambiguous = [p for p in pairs if any("Ambiguous" in problem for problem in p["problems"])]
        assert ambiguous and ambiguous[0]["status"] == "problem"


class TestAmbiguousLayoutFails:
    def _ambiguous_root(self, tmp_path):
        _write_skill(tmp_path / "a" / "one", "demo-skill")
        _write_skill(tmp_path / "b" / "two", "demo-skill")
        evals_dir = tmp_path / "examples" / "demo" / "evals"
        evals_dir.mkdir(parents=True)
        (evals_dir / "evals.json").write_text(
            json.dumps(
                {
                    "skill_name": "demo-skill",
                    "evals": [
                        {
                            "id": "c1",
                            "prompt": "p",
                            "expected_output": "o",
                            "assertions": ["The output is not empty"],
                        }
                    ],
                }
            )
        )
        return tmp_path

    def test_validate_all_fails_on_ambiguous(self, tmp_path):
        root = self._ambiguous_root(tmp_path)
        result = CliRunner().invoke(app, ["validate-all", "--root", str(root)])
        assert result.exit_code == 1, result.output
        assert "Ambiguous" in result.output

    def test_run_all_plan_only_fails_on_ambiguous(self, tmp_path):
        root = self._ambiguous_root(tmp_path)
        result = CliRunner().invoke(
            app,
            [
                "run-all",
                "--root",
                str(root),
                "--plan-only",
                "--agent",
                "fake",
                "--workspace",
                str(tmp_path / "ws"),
            ],
        )
        assert result.exit_code == 1, result.output
        assert "Ambiguous" in result.output


class TestHarborSandboxGate:
    def test_codex_sandbox_non_default_errors_on_harbor(self, tmp_path):
        skill = tmp_path / "demo"
        skill.mkdir()
        (skill / "SKILL.md").write_text("---\nname: demo\ndescription: demo\n---\n\nBody.\n")
        evals = tmp_path / "evals.json"
        evals.write_text(json.dumps({"skill_name": "demo", "evals": []}))
        result = CliRunner().invoke(
            app,
            [
                "run",
                "--skill",
                str(skill),
                "--evals",
                str(evals),
                "--backend",
                "harbor",
                "--agent",
                "codex",
                "--codex-sandbox",
                "read-only",
            ],
        )
        assert result.exit_code == 1, result.output
        assert "not supported on the Harbor backend" in result.output
