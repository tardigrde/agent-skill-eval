from __future__ import annotations

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor

import pytest

from agent_skill_eval.validation import EvalSuiteValidationError, load_and_validate_suite
from agent_skill_eval.workspace import WorkspaceManager


@pytest.fixture
def manager(tmp_path):
    return WorkspaceManager(base_dir=tmp_path)


class TestCreateWorkspace:
    def test_creates_directory(self, manager, tmp_path):
        ws = manager.create_workspace("test-ws")
        assert ws.exists()
        assert ws.is_dir()

    def test_initializes_git_repo(self, manager):
        ws = manager.create_workspace("test-ws")
        assert (ws / ".git").exists()

    def test_creates_initial_commit(self, manager):
        ws = manager.create_workspace("test-ws")
        result = subprocess.run(
            ["git", "log", "--oneline"],
            cwd=ws,
            capture_output=True,
            text=True,
        )
        assert "Initial commit" in result.stdout

    def test_copies_fixture_files(self, manager, tmp_path):
        fixture = tmp_path / "fixture.txt"
        fixture.write_text("test content")
        ws = manager.create_workspace("test-ws", {"fixture.txt": fixture})
        assert (ws / "fixture.txt").exists()
        assert (ws / "fixture.txt").read_text() == "test content"

    def test_fixture_files_are_in_the_baseline_commit(self, manager, tmp_path):
        """Fixtures must be tracked, or file_unchanged/git_clean see them as agent edits."""
        fixture = tmp_path / "fixture.txt"
        fixture.write_text("test content")
        ws = manager.create_workspace("test-ws", {"fixture.txt": fixture})

        tracked = subprocess.run(["git", "ls-files"], cwd=ws, capture_output=True, text=True, check=True)
        assert "fixture.txt" in tracked.stdout.splitlines()
        status = subprocess.run(["git", "status", "--porcelain"], cwd=ws, capture_output=True, text=True, check=True)
        assert status.stdout.strip() == ""

    def test_fixture_directories_are_tracked(self, manager, tmp_path):
        fixture_dir = tmp_path / "files"
        fixture_dir.mkdir()
        (fixture_dir / "input.json").write_text("{}")
        ws = manager.create_workspace("test-ws", {"files": fixture_dir})
        tracked = subprocess.run(["git", "ls-files"], cwd=ws, capture_output=True, text=True, check=True)
        assert "files/input.json" in tracked.stdout.splitlines()

    def test_committed_skill_paths_do_not_dirty_the_workspace(self, manager, tmp_path):
        """The installed skill is harness input, not an agent change."""
        ws = manager.create_workspace("test-ws")
        skill_dir = ws / ".fake" / "skills" / "demo"
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text("---\nname: demo\ndescription: d\n---\nbody")
        committed = manager.commit_paths(ws, [skill_dir], "Install skill demo")
        assert committed
        status = subprocess.run(["git", "status", "--porcelain"], cwd=ws, capture_output=True, text=True, check=True)
        assert status.stdout.strip() == ""
        again = manager.commit_paths(ws, [skill_dir], "Install skill demo")
        assert not again

    def test_replaces_existing_workspace(self, manager):
        ws1 = manager.create_workspace("test-ws")
        (ws1 / "marker.txt").write_text("old")
        ws2 = manager.create_workspace("test-ws")
        assert not (ws2 / "marker.txt").exists()

    def test_tracks_workspaces(self, manager):
        ws = manager.create_workspace("test-ws")
        assert ws in manager.workspaces

    def test_same_name_workspaces_are_unique_under_threads(self, manager):
        """Parallel suites must never share a workspace path.

        Regression: workspace names carried no skill/run discriminator, so
        concurrent suites rmtree'd and git-init'd each other's directories.
        """

        def create(_index):
            return manager.create_workspace("explicit-invoke-opencode-ws")

        with ThreadPoolExecutor(max_workers=4) as pool:
            created = list(pool.map(create, range(8)))

        assert len(set(created)) == len(created)
        for ws in created:
            assert (ws / ".git").exists()

    def test_exclude_paths_hides_skill_from_git_status(self, manager):
        ws = manager.create_workspace("test-ws")
        skill_dir = ws / ".fake" / "skills" / "demo"
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text("---\nname: demo\ndescription: d\n---\nbody")

        assert manager.exclude_paths(ws, [skill_dir])

        status = subprocess.run(["git", "status", "--porcelain"], cwd=ws, capture_output=True, text=True, check=True)
        assert status.stdout.strip() == ""
        log = subprocess.run(["git", "log", "--oneline"], cwd=ws, capture_output=True, text=True, check=True)
        assert "Install skill" not in log.stdout

    def test_copy_files_leaves_uncommitted_changes(self, manager, tmp_path):
        fixture = tmp_path / "feature.py"
        fixture.write_text("new feature")
        ws = manager.create_workspace("test-ws")
        manager.copy_files(ws, {"feature.py": fixture})

        status = subprocess.run(["git", "status", "--porcelain"], cwd=ws, capture_output=True, text=True, check=True)
        assert "feature.py" in status.stdout
        tracked = subprocess.run(["git", "ls-files"], cwd=ws, capture_output=True, text=True, check=True)
        assert "feature.py" not in tracked.stdout.splitlines()


class TestUncommittedFixtureValidation:
    def test_missing_uncommitted_fixture_fails_validation(self, tmp_path):
        evals_dir = tmp_path / "evals"
        evals_dir.mkdir()
        (evals_dir / "evals.json").write_text(
            json.dumps(
                {
                    "skill_name": "demo",
                    "evals": [
                        {
                            "id": "case-1",
                            "prompt": "ship it",
                            "expected_output": "done",
                            "uncommitted_files": ["files/missing.py"],
                        }
                    ],
                }
            )
        )
        with pytest.raises(EvalSuiteValidationError, match="missing.py"):
            load_and_validate_suite(evals_dir / "evals.json")


class TestCleanup:
    def test_removes_workspace_directory(self, manager):
        ws = manager.create_workspace("test-ws")
        assert ws.exists()
        manager.cleanup(ws)
        assert not ws.exists()

    def test_removes_from_tracking(self, manager):
        ws = manager.create_workspace("test-ws")
        manager.cleanup(ws)
        assert ws not in manager.workspaces

    def test_cleanup_all(self, manager):
        ws1 = manager.create_workspace("test-ws-1")
        ws2 = manager.create_workspace("test-ws-2")
        manager.cleanup_all()
        assert not ws1.exists()
        assert not ws2.exists()
        assert len(manager.workspaces) == 0


class TestCloneRepo:
    def test_clone_repo_configures_workspace(self, tmp_path):
        # 1. Create a source git repository
        source_dir = tmp_path / "source"
        source_dir.mkdir()
        subprocess.run(["git", "init", "-b", "main"], cwd=source_dir, capture_output=True, check=True)
        subprocess.run(["git", "config", "user.email", "src@test.com"], cwd=source_dir, capture_output=True, check=True)
        subprocess.run(["git", "config", "user.name", "Source"], cwd=source_dir, capture_output=True, check=True)
        (source_dir / "readme.md").write_text("Hello source")
        subprocess.run(["git", "add", "."], cwd=source_dir, capture_output=True, check=True)
        subprocess.run(
            ["git", "commit", "-m", "initial source commit"],
            cwd=source_dir,
            capture_output=True,
            check=True,
        )

        # 2. Use WorkspaceManager to clone this repo
        manager = WorkspaceManager(base_dir=tmp_path / "workspaces", source_repo=str(source_dir))
        ws = manager.create_workspace("cloned-ws")

        # 3. Assert repository exists and is a clone
        assert ws.exists()
        assert (ws / "readme.md").exists()
        assert (ws / "readme.md").read_text() == "Hello source"

        # 4. Assert git configs are correctly set in the cloned workspace
        email_res = subprocess.run(
            ["git", "config", "user.email"],
            cwd=ws,
            capture_output=True,
            text=True,
            check=True,
        )
        assert email_res.stdout.strip() == "eval@agent-skill-eval.local"

        name_res = subprocess.run(
            ["git", "config", "user.name"],
            cwd=ws,
            capture_output=True,
            text=True,
            check=True,
        )
        assert name_res.stdout.strip() == "Skill Eval"

    def test_clone_repo_commits_fixtures(self, tmp_path):
        source_dir = tmp_path / "source"
        source_dir.mkdir()
        subprocess.run(["git", "init", "-b", "main"], cwd=source_dir, capture_output=True, check=True)
        subprocess.run(["git", "config", "user.email", "src@test.com"], cwd=source_dir, capture_output=True, check=True)
        subprocess.run(["git", "config", "user.name", "Source"], cwd=source_dir, capture_output=True, check=True)
        (source_dir / "readme.md").write_text("Hello source")
        subprocess.run(["git", "add", "."], cwd=source_dir, capture_output=True, check=True)
        subprocess.run(
            ["git", "commit", "-m", "initial source commit"], cwd=source_dir, capture_output=True, check=True
        )

        fixture = tmp_path / "fixture.txt"
        fixture.write_text("test content")
        manager = WorkspaceManager(base_dir=tmp_path / "workspaces", source_repo=str(source_dir))
        ws = manager.create_workspace("cloned-ws", {"fixture.txt": fixture})

        status = subprocess.run(["git", "status", "--porcelain"], cwd=ws, capture_output=True, text=True, check=True)
        assert status.stdout.strip() == ""
        tracked = subprocess.run(["git", "ls-files"], cwd=ws, capture_output=True, text=True, check=True)
        assert "fixture.txt" in tracked.stdout.splitlines()
