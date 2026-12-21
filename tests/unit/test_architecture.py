"""M2 architecture regression tests: modularity, layering, ExecutionBackend, _copy_grader, rerun-failed."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from agent_skill_eval.backends import (
    BackendCapabilities,
    HarborBackend,
    NativeBackend,
    RunRequest,
    get_backend,
)
from agent_skill_eval.cli import app
from agent_skill_eval.harbor.export import _copy_grader
from agent_skill_eval.models import AgentType

SRC_ROOT = Path(__file__).resolve().parents[2] / "src" / "agent_skill_eval"


class TestLayeringAndImports:
    def test_no_deferred_intra_package_imports(self) -> None:
        """Every agent_skill_eval import inside src/ must live at module top level (no cycle masks)."""
        offenders: list[str] = []
        for py_file in sorted(SRC_ROOT.rglob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    for child in ast.walk(node):
                        if isinstance(child, ast.ImportFrom) and (child.module or "").startswith("agent_skill_eval"):
                            rel = py_file.relative_to(SRC_ROOT)
                            offenders.append(f"{rel}:{child.lineno}: from {child.module} import ...")
                        elif isinstance(child, ast.Import):
                            for alias in child.names:
                                if alias.name.startswith("agent_skill_eval"):
                                    rel = py_file.relative_to(SRC_ROOT)
                                    offenders.append(f"{rel}:{child.lineno}: import {alias.name}")
        assert offenders == [], f"Found deferred intra-package imports: {offenders}"

    def test_infra_layer_imports_no_other_package_layers(self) -> None:
        offenders: list[str] = []
        for py_file in sorted((SRC_ROOT / "infra").rglob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.ImportFrom)
                    and (node.module or "").startswith("agent_skill_eval")
                    and not (node.module or "").startswith("agent_skill_eval.infra")
                ):
                    offenders.append(f"{py_file.name}:{node.lineno}: {node.module}")
        assert offenders == [], f"infra/ must not import higher layers: {offenders}"

    def test_reports_and_discovery_never_import_cli(self) -> None:
        targets = [*sorted((SRC_ROOT / "reports").rglob("*.py")), SRC_ROOT / "discovery.py"]
        offenders: list[str] = []
        for py_file in targets:
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("agent_skill_eval.cli"):
                    offenders.append(f"{py_file.relative_to(SRC_ROOT)}:{node.lineno}: {node.module}")
        assert offenders == [], f"reports/ and discovery.py must not depend on cli/: {offenders}"


class TestExecutionBackendContract:
    def test_registry_returns_backends_with_capabilities(self) -> None:
        native = get_backend("native")
        harbor = get_backend("harbor")
        assert isinstance(native, NativeBackend)
        assert isinstance(harbor, HarborBackend)
        assert isinstance(native.capabilities, BackendCapabilities)
        assert isinstance(harbor.capabilities, BackendCapabilities)
        assert harbor.capabilities.isolated is True
        assert native.capabilities.isolated is False
        assert harbor.capabilities.supports_fake_agent is False
        assert native.capabilities.supports_fake_agent is True
        assert harbor.capabilities.supports_resume is False
        assert native.capabilities.supports_resume is True

        with pytest.raises(ValueError, match="Unknown backend"):
            get_backend("docker-compose")

    def test_harbor_backend_validates_unsupported_options_fail_fast(self, tmp_path: Path) -> None:
        harbor = get_backend("harbor")
        req = RunRequest(
            skill_path=tmp_path,
            evals_path=tmp_path / "evals.json",
            workspace_base=tmp_path / "ws",
            agents=[AgentType.FAKE],
            resume=True,
            codex_sandbox="read-only",
        )
        errors = harbor.validate_request(req)
        assert any("resume" in e for e in errors)
        assert any("codex-sandbox" in e for e in errors)
        assert any("fake" in e for e in errors)
        assert any("--agent-model" in e for e in errors)


class TestCopyGraderFullPackage:
    def test_copy_grader_includes_modular_subpackages_and_skips_bytecode(self, tmp_path: Path) -> None:
        dest_tests = tmp_path / "tests"
        dest_tests.mkdir()
        _copy_grader(dest_tests)

        pkg = dest_tests / "agent_skill_eval"
        assert (pkg / "__init__.py").is_file()
        assert (pkg / "graders" / "__init__.py").is_file()
        assert (pkg / "graders" / "registry.py").is_file()
        assert (pkg / "graders" / "deterministic.py").is_file()
        assert (pkg / "graders" / "llm_judge.py").is_file()
        assert (pkg / "harbor" / "verifier.py").is_file()
        assert (pkg / "infra" / "subprocess.py").is_file()
        assert list(pkg.rglob("__pycache__")) == []
        assert list(pkg.rglob("*.pyc")) == []


class TestRerunFailedExecution:
    def _create_failed_run_all_manifest(self, tmp_path: Path) -> tuple[Path, Path]:
        repo = tmp_path / "repo"
        skill_dir = repo / "skills" / "demo-skill"
        evals_dir = skill_dir / "evals"
        evals_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text("---\nname: demo-skill\ndescription: Demo skill\n---\n\nBody.\n")
        (evals_dir / "evals.json").write_text(
            json.dumps(
                {
                    "skill_name": "demo-skill",
                    "evals": [
                        {
                            "id": "demo-case",
                            "prompt": "Return plain text.",
                            "expected_output": "never-present",
                            "side_effect_level": "static",
                            "assertions": ["The output contains `never-present`"],
                        }
                    ],
                }
            )
        )
        ws = tmp_path / "workspace"
        res = CliRunner().invoke(
            app,
            [
                "run-all",
                "--root",
                str(repo),
                "--agent",
                "fake",
                "--workspace",
                str(ws),
                "--grader-model",
                "",
                "--no-baseline",
                "--side-effect-level",
                "static",
            ],
        )
        assert res.exit_code == 0, res.output
        return repo, ws / "run-all-iteration-1.json"

    def test_rerun_failed_dry_run_prints_without_executing(self, tmp_path: Path) -> None:
        _, manifest = self._create_failed_run_all_manifest(tmp_path)
        rerun_ws = tmp_path / "dry-run-ws"

        result = CliRunner().invoke(
            app,
            [
                "rerun-failed",
                "--from",
                str(manifest),
                "--workspace",
                str(rerun_ws),
                "--dry-run",
                "--format",
                "json",
            ],
        )
        assert result.exit_code == 0, result.output
        payload = json.loads(result.output)
        assert payload["executed"] is False
        assert len(payload["commands"]) == 1
        assert not rerun_ws.exists()

    def test_rerun_failed_executes_and_writes_rerun_artifacts(self, tmp_path: Path) -> None:
        _, manifest = self._create_failed_run_all_manifest(tmp_path)
        rerun_ws = tmp_path / "executed-ws"

        result = CliRunner().invoke(
            app,
            [
                "rerun-failed",
                "--from",
                str(manifest),
                "--workspace",
                str(rerun_ws),
                "--format",
                "json",
            ],
        )
        assert result.exit_code == 0, result.output
        payload = json.loads(result.output)
        assert payload["executed"] is True
        assert len(payload["results"]) == 1
        assert payload["results"][0]["ok"] is True
        assert (rerun_ws / "demo-skill-workspace" / "iteration-1" / "summary.json").is_file()
