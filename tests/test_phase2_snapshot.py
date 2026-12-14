"""Phase 2 capture acceptance tests (plan.md items 15, 19)."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from agent_skill_eval.cli import app
from agent_skill_eval.redaction import credential_values, redact_text
from agent_skill_eval.snapshot import capture_snapshot, list_workspace


def _ws(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / ".git").mkdir()
    (ws / ".git" / "config").write_text("x")
    return ws


class TestListing:
    def test_git_excluded_and_symlink_recorded(self, tmp_path):
        ws = _ws(tmp_path)
        (ws / "a.txt").write_text("hello")
        (ws / "link.txt").symlink_to(ws / "a.txt")
        entries, truncated = list_workspace(ws)
        paths = {e["path"]: e for e in entries}
        assert not truncated
        assert ".git/config" not in paths
        assert paths["a.txt"]["sha256"]
        assert paths["link.txt"]["type"] == "symlink"
        assert paths["link.txt"]["sha256"] is None


class TestCapture:
    def test_reasons_and_redaction(self, tmp_path, monkeypatch):
        ws = _ws(tmp_path)
        monkeypatch.setenv("ASE_TEST_SECRET_TOKEN", "supersecretvalue123")
        (ws / "data.txt").write_text("token supersecretvalue123 ok\n")
        (ws / ".env").write_text("ASE_TEST_SECRET_TOKEN=supersecretvalue123\n")
        (ws / "big.bin").write_bytes(b"x" * (300 * 1024))
        (ws / "blob.dat").write_bytes(b"a\0b")
        (ws / "real.txt").write_text("real")
        (ws / "link.txt").symlink_to(ws / "real.txt")

        pre, pre_trunc = list_workspace(ws)
        config_dir = tmp_path / "cfg"
        manifest = capture_snapshot(
            workspace=ws,
            config_dir=config_dir,
            eval_id="c1",
            agent="fake",
            with_skill=True,
            run_index=1,
            skill_name="demo",
            skill_hash="abc",
            eval_case_hash="def",
            fixture_hash_map={},
            structured_paths=["data.txt", ".env", "gone.txt"],
            changed_files=["big.bin", "blob.dat", "link.txt", "real.txt"],
            pre_listing=pre,
            pre_truncated=pre_trunc,
        )
        assert manifest["schema_version"] == 1
        reasons = {s["path"]: s["reason"] for s in manifest["skipped"]}
        assert reasons[".env"] == "secret_excluded"
        assert reasons["gone.txt"] == "missing"
        assert reasons["big.bin"] == "too_large"
        assert reasons["blob.dat"] == "binary"
        assert reasons["link.txt"] == "symlink"

        stored = (config_dir / "snapshot" / "files" / "data.txt").read_text()
        assert "supersecretvalue123" not in stored
        assert "***REDACTED***" in stored
        assert manifest["redactions"] >= 1
        assert any(f["path"] == "data.txt" and f["redacted"] for f in manifest["files"])

        listing = json.loads((config_dir / "snapshot" / "listing.json").read_text())
        assert {e["path"] for e in listing["pre"]} >= {"data.txt", "real.txt"}


class TestRedaction:
    def test_exact_values_only(self, monkeypatch):
        monkeypatch.setenv("MY_API_TOKEN", "exact-secret-value-123")
        monkeypatch.setenv("SHORT_TOKEN", "abc")
        values = credential_values()
        assert "exact-secret-value-123" in values
        assert "abc" not in values
        text, count = redact_text("x exact-secret-value-123 y exact-secret-value-123", values)
        assert count == 2
        assert "exact-secret-value-123" not in text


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
                            }
                        ],
                    }
                ],
            }
        )
    )
    return skill, evals


def _find_configs(base: Path) -> list[Path]:
    return sorted(base.rglob("snapshot/manifest.json"))


class TestRunnerCapture:
    def test_fake_run_captures_snapshot(self, tmp_path):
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
        manifests = _find_configs(out)
        assert manifests, result.output
        for manifest_path in manifests:
            manifest = json.loads(manifest_path.read_text())
            assert manifest["schema_version"] == 1
            assert manifest["eval_case_hash"]
            paths = {f["path"] for f in manifest["files"]}
            assert "created.txt" in paths
            assert "data.txt" in paths

    def test_no_regrade_snapshot_opt_out(self, tmp_path):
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
                "--no-regrade-snapshot",
                "--workspace",
                str(out),
            ],
        )
        assert result.exit_code == 0, result.output
        assert _find_configs(out) == []

    def test_regrade_manifest_written(self, tmp_path):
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
        manifest_path = next(out.rglob("regrade_manifest.json"))
        manifest = json.loads(manifest_path.read_text())
        assert manifest["schema_version"] == 1
        assert manifest["runs"] and manifest["runs"][0]["files"] >= 2

    def test_secret_path_variants(self, tmp_path):
        from agent_skill_eval.snapshot import _is_secret_path

        for rel in (
            "secrets/prod.txt",
            "config/credentials/prod.json",
            ".kube/config",
            ".npmrc",
            "api-key.json",
            "token.txt",
            ".env",
        ):
            assert _is_secret_path(rel), rel
        for rel in (".env.example", "secretary.txt", "notes.txt"):
            assert not _is_secret_path(rel), rel

    def test_keep_workspace_flag(self, tmp_path):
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
                "--keep-workspace",
                "--workspace",
                str(out),
            ],
        )
        assert result.exit_code == 0, result.output
        trajectory = next(out.rglob("trajectory.json"))
        events = json.loads(trajectory.read_text())
        created = [e for e in events if e["event"] == "workspace_created"]
        assert created and Path(created[0]["path"]).exists()
