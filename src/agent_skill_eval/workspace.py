from __future__ import annotations

import hashlib
import re
import shutil
import tempfile
import threading
import uuid
from pathlib import Path

from rich.console import Console

from agent_skill_eval.git_state import safe_git_env
from agent_skill_eval.infra.subprocess import (
    DEFAULT_GIT_NETWORK_TIMEOUT,
    DEFAULT_LOCAL_CMD_TIMEOUT,
    run_cmd,
)

console = Console()


class WorkspaceManager:
    def __init__(self, base_dir: Path | None = None, source_repo: str | None = None):
        self.base_dir = base_dir or Path(tempfile.gettempdir())
        self.source_repo = source_repo
        self.workspaces: list[Path] = []
        self._bare_remotes: dict[Path, Path] = {}
        self._mirror_lock = threading.Lock()
        self._mirror_path: Path | None = None

    def create_workspace(
        self,
        name: str,
        fixture_files: dict[str, Path] | None = None,
        *,
        local_remote: bool = False,
    ) -> Path:
        safe_name = re.sub(r"[^A-Za-z0-9._-]+", "-", str(name)).strip("._-")[:80] or "ws"
        # Unique suffix per call: parallel suites (and parallel processes
        # sharing a base dir) must never share a workspace path, or their
        # rmtree/mkdir/git-init steps race each other.
        workspace = self.base_dir / f"agent-skill-eval-{safe_name}-{uuid.uuid4().hex[:8]}"
        if not workspace.resolve(strict=False).is_relative_to(self.base_dir.resolve(strict=False)):
            raise ValueError(f"Workspace path escapes base_dir: {workspace}")
        if workspace.exists():
            shutil.rmtree(workspace)

        if self.source_repo:
            self._clone_repo(workspace)
        else:
            workspace.mkdir(parents=True, exist_ok=True)
            self._init_git_repo(workspace)

        if fixture_files:
            self._copy_fixtures(workspace, fixture_files)

        # Fixtures belong to the baseline: leaving them untracked makes
        # file_unchanged / git_clean / side-effect contracts report the eval's
        # own inputs as agent edits. Fresh workspaces still get the historical
        # "Initial commit" (even without fixtures) so HEAD exists.
        if self.source_repo:
            self._commit_all(workspace, "Add eval fixtures")
        else:
            self._commit_all(workspace, "Initial commit", allow_empty=True)

        if local_remote:
            # Always isolate origin to a local bare remote when local_remote=True,
            # even if --source-repo was given, so local-only suites never push upstream.
            self._attach_local_bare_remote(workspace)

        self.workspaces.append(workspace)
        return workspace

    def _attach_local_bare_remote(self, workspace: Path) -> Path:
        bare_remote = workspace.parent / f"{workspace.name}.origin.git"
        if bare_remote.exists():
            shutil.rmtree(bare_remote)
        env = safe_git_env(workspace)
        run_cmd(
            ["git", "init", "--bare", "-q", str(bare_remote)],
            cwd=workspace.parent,
            timeout=DEFAULT_LOCAL_CMD_TIMEOUT,
            capture_output=True,
            text=True,
            check=True,
            env=env,
        )
        has_origin = (
            run_cmd(
                ["git", "remote", "get-url", "origin"],
                cwd=workspace,
                timeout=DEFAULT_LOCAL_CMD_TIMEOUT,
                capture_output=True,
                text=True,
                check=False,
                env=env,
            ).returncode
            == 0
        )
        remote_cmd = (
            ["git", "remote", "set-url", "origin", str(bare_remote)]
            if has_origin
            else ["git", "remote", "add", "origin", str(bare_remote)]
        )
        run_cmd(
            remote_cmd,
            cwd=workspace,
            timeout=DEFAULT_LOCAL_CMD_TIMEOUT,
            capture_output=True,
            text=True,
            check=True,
            env=env,
        )
        run_cmd(
            ["git", "push", "-q", "-u", "origin", "HEAD"],
            cwd=workspace,
            timeout=DEFAULT_LOCAL_CMD_TIMEOUT,
            capture_output=True,
            text=True,
            check=True,
            env=env,
        )
        self._bare_remotes[workspace] = bare_remote
        self.workspaces.append(bare_remote)
        return bare_remote

    def copy_files(self, workspace: Path, fixture_files: dict[str, Path]) -> None:
        """Copy fixture files into an existing workspace without committing."""
        self._copy_fixtures(workspace, fixture_files)

    @staticmethod
    def exclude_paths(workspace: Path, paths: list[Path]) -> bool:
        """Exclude paths from git tracking via .git/info/exclude.

        Used for the installed skill: it is eval input, not an agent edit,
        and excluding it keeps `git status` clean without polluting the
        baseline history with a skill-install commit (which agents then
        see as the latest commit and must work around in git workflows).
        Returns False when the workspace has no .git directory to write to.
        """
        exclude_file = workspace / ".git" / "info" / "exclude"
        if not exclude_file.parent.is_dir():
            return False
        existing: set[str] = set()
        if exclude_file.exists():
            existing = {line.strip() for line in exclude_file.read_text().splitlines()}
        new_lines: list[str] = []
        for path in paths:
            try:
                rel = path.relative_to(workspace).as_posix().rstrip("/")
            except ValueError:
                continue
            line = f"/{rel}/" if path.is_dir() else f"/{rel}"
            if line not in existing:
                new_lines.append(line)
                existing.add(line)
        if new_lines:
            with exclude_file.open("a", encoding="utf-8") as f:
                for line in new_lines:
                    f.write(line + "\n")
        return True

    @staticmethod
    def _assert_dest_within(workspace: Path, dest: Path) -> None:
        """Reject destinations that resolve outside the workspace.

        ``Path.resolve(strict=False)`` follows symlinks in existing path
        components, so a cloned repo (or fixture) that plants a symlinked
        directory cannot redirect a later copy outside the workspace.
        """
        root = workspace.resolve()
        resolved = dest.resolve(strict=False)
        if not resolved.is_relative_to(root):
            raise ValueError(f"Refusing to write outside the workspace: {dest} resolves to {resolved}")

    @staticmethod
    def _reject_git_target(rel_path: str) -> None:
        # A fixture must never write into .git (hooks there would execute
        # during the baseline commit below).
        if ".git" in Path(rel_path).parts:
            raise ValueError(f"Refusing fixture target inside .git: {rel_path!r}")

    @classmethod
    def _copy_fixtures(cls, workspace: Path, fixture_files: dict[str, Path]) -> None:
        for rel_path, src_path in fixture_files.items():
            cls._reject_git_target(rel_path)
            dest = workspace / rel_path
            cls._assert_dest_within(workspace, dest)
            dest.parent.mkdir(parents=True, exist_ok=True)
            cls._assert_dest_within(workspace, dest)
            if src_path.is_dir():
                # Check every mirrored destination (following source dir
                # symlinks with a cycle guard) before copytree writes
                # through any pre-existing symlinked components.
                for rel in cls._mirror_relpaths(src_path):
                    cls._reject_git_target(rel.as_posix())
                    cls._assert_dest_within(workspace, dest / rel)
                shutil.copytree(src_path, dest, dirs_exist_ok=True)
            else:
                shutil.copy2(src_path, dest)

    @staticmethod
    def _mirror_relpaths(src_dir: Path) -> list[Path]:
        rels: list[Path] = []

        def visit(logical_dir: Path, rel_dir: Path, ancestors: frozenset[Path]) -> None:
            try:
                entries = sorted(logical_dir.iterdir(), key=lambda p: p.name)
            except OSError:
                return
            for entry in entries:
                rel = rel_dir / entry.name
                rels.append(rel)
                try:
                    if entry.is_dir():
                        resolved = entry.resolve(strict=False)
                        if resolved not in ancestors:
                            visit(entry, rel, ancestors | {resolved})
                except OSError:
                    continue

        visit(src_dir, Path("."), frozenset({src_dir.resolve(strict=False)}))
        return [r for r in rels if r.as_posix() != "."]

    @staticmethod
    def _commit_all(workspace: Path, message: str, allow_empty: bool = False) -> bool:
        # Baseline commits run host-side on a tree that may contain planted
        # .git/config or hooks: use safe env (hooks/fsmonitor disabled).
        # Identity still comes from the repo-local config set at init/clone.
        env = safe_git_env(workspace)
        run_cmd(
            ["git", "add", "-A"],
            cwd=workspace,
            timeout=DEFAULT_LOCAL_CMD_TIMEOUT,
            capture_output=True,
            text=False,
            check=True,
            env=env,
        )
        if not allow_empty:
            staged = run_cmd(
                ["git", "diff", "--cached", "--quiet"],
                cwd=workspace,
                timeout=DEFAULT_LOCAL_CMD_TIMEOUT,
                capture_output=True,
                text=False,
                check=False,
                env=safe_git_env(workspace),
            )
            if staged.returncode == 0:
                return False
        commit_args = ["git", "commit", "-m", message]
        if allow_empty:
            commit_args.append("--allow-empty")
        run_cmd(
            commit_args,
            cwd=workspace,
            timeout=DEFAULT_LOCAL_CMD_TIMEOUT,
            capture_output=True,
            text=False,
            check=True,
            env=env,
        )
        return True

    def commit_paths(self, workspace: Path, paths: list[Path], message: str) -> bool:
        """Commit specific paths (e.g. the installed skill) into the baseline.

        Returns False when the paths were already committed (no staged
        changes), so callers can avoid empty commits.
        """
        if not paths:
            return False
        env = safe_git_env(workspace)
        run_cmd(
            ["git", "add", "-A", "--", *(str(path) for path in paths)],
            cwd=workspace,
            timeout=DEFAULT_LOCAL_CMD_TIMEOUT,
            capture_output=True,
            text=False,
            check=True,
            env=env,
        )
        staged = run_cmd(
            ["git", "diff", "--cached", "--quiet"],
            cwd=workspace,
            timeout=DEFAULT_LOCAL_CMD_TIMEOUT,
            capture_output=True,
            text=False,
            check=False,
            env=safe_git_env(workspace),
        )
        if staged.returncode == 0:
            return False
        run_cmd(
            ["git", "commit", "-m", message],
            cwd=workspace,
            timeout=DEFAULT_LOCAL_CMD_TIMEOUT,
            capture_output=True,
            text=False,
            check=True,
            env=env,
        )
        return True

    def _ensure_mirror(self) -> Path:
        """Clone or refresh a local bare mirror once per WorkspaceManager instance."""
        assert self.source_repo is not None
        with self._mirror_lock:
            if self._mirror_path is not None and self._mirror_path.is_dir():
                return self._mirror_path
            cache_root = self.base_dir / ".ase-mirror-cache"
            cache_root.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256(self.source_repo.encode("utf-8")).hexdigest()[:16]
            mirror = cache_root / f"{digest}.git"
            safe_opts = [
                "-c",
                "core.fsmonitor=",
                "-c",
                "core.hooksPath=/dev/null",
                "-c",
                "protocol.ext.allow=never",
            ]
            if (mirror / "HEAD").is_file():
                fetch = run_cmd(
                    ["git", *safe_opts, "-C", str(mirror), "fetch", "--prune", "origin"],
                    timeout=DEFAULT_GIT_NETWORK_TIMEOUT,
                    capture_output=True,
                    text=False,
                    check=False,
                )
                if fetch.returncode != 0:
                    shutil.rmtree(mirror, ignore_errors=True)
            if not (mirror / "HEAD").is_file():
                run_cmd(
                    ["git", *safe_opts, "clone", "--mirror", self.source_repo, str(mirror)],
                    timeout=DEFAULT_GIT_NETWORK_TIMEOUT,
                    capture_output=True,
                    text=False,
                    check=True,
                )
            self._mirror_path = mirror
            return mirror

    def _clone_repo(self, workspace: Path) -> None:
        if self.source_repo and self.source_repo.strip().startswith("-"):
            raise ValueError("Refusing a source repo that starts with '-' (would parse as a git option).")
        if self.source_repo and self.source_repo.strip().lower().startswith("ext::"):
            raise ValueError("Refusing to clone a source repo with the ext:: transport.")
        # Keep global config (credential helpers, rewrites) for clone/push,
        # but disable repo-executable config and ext transports per-command.
        assert self.source_repo is not None
        mirror = self._ensure_mirror()
        run_cmd(
            [
                "git",
                "-c",
                "core.fsmonitor=",
                "-c",
                "core.hooksPath=/dev/null",
                "-c",
                "protocol.ext.allow=never",
                "clone",
                "--no-hardlinks",
                str(mirror),
                str(workspace),
            ],
            timeout=DEFAULT_GIT_NETWORK_TIMEOUT,
            capture_output=True,
            text=False,
            check=True,
        )
        # Immediately restore origin to the real upstream source_repo so any
        # pushes performed by the agent target the real repository, not the cache.
        run_cmd(
            ["git", "remote", "set-url", "origin", self.source_repo],
            cwd=workspace,
            timeout=DEFAULT_LOCAL_CMD_TIMEOUT,
            capture_output=True,
            text=False,
            check=True,
        )
        run_cmd(
            ["git", "config", "user.email", "eval@agent-skill-eval.local"],
            cwd=workspace,
            timeout=DEFAULT_LOCAL_CMD_TIMEOUT,
            capture_output=True,
            text=False,
            check=True,
        )
        run_cmd(
            ["git", "config", "user.name", "Skill Eval"],
            cwd=workspace,
            timeout=DEFAULT_LOCAL_CMD_TIMEOUT,
            capture_output=True,
            text=False,
            check=True,
        )

    def _init_git_repo(self, workspace: Path) -> None:
        run_cmd(
            ["git", "init", "-b", "main"],
            cwd=workspace,
            timeout=DEFAULT_LOCAL_CMD_TIMEOUT,
            capture_output=True,
            text=False,
            check=True,
        )
        run_cmd(
            ["git", "config", "user.email", "eval@agent-skill-eval.local"],
            cwd=workspace,
            timeout=DEFAULT_LOCAL_CMD_TIMEOUT,
            capture_output=True,
            text=False,
            check=True,
        )
        run_cmd(
            ["git", "config", "user.name", "Skill Eval"],
            cwd=workspace,
            timeout=DEFAULT_LOCAL_CMD_TIMEOUT,
            capture_output=True,
            text=False,
            check=True,
        )

    def cleanup(self, workspace: Path) -> None:
        bare_remote = self._bare_remotes.pop(workspace, None)
        if bare_remote is not None:
            if bare_remote.exists():
                shutil.rmtree(bare_remote)
            if bare_remote in self.workspaces:
                self.workspaces.remove(bare_remote)
        if workspace.exists():
            shutil.rmtree(workspace)
        if workspace in self.workspaces:
            self.workspaces.remove(workspace)

    def cleanup_all(self) -> None:
        for ws in self.workspaces[:]:
            self.cleanup(ws)
