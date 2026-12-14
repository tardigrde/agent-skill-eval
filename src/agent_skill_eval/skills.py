from __future__ import annotations

import hashlib
import re
import shutil
from pathlib import Path

import yaml

from agent_skill_eval.models import AgentType

SKILL_PATHS = {
    AgentType.OPENCODE: [".opencode/skills"],
    AgentType.CLAUDE_CODE: [".claude/skills"],
    # Codex discovers repository skills in ``.agents/skills`` (the first
    # entry, used as the primary install target). Older Codex builds also
    # scanned ``.codex/skills``; keep writing there for compatibility.
    AgentType.CODEX: [".agents/skills", ".codex/skills"],
    AgentType.FAKE: [".fake/skills"],
}


class SkillInstaller:
    def __init__(self, skill_path: Path, allow_external_skill_links: bool = False):
        self.skill_path = skill_path
        self.skill_name = skill_path.name
        self.skill_md = skill_path / "SKILL.md"
        # SKILL.md itself may be reached through a symlinked skill directory
        # (a skill-farm checkout); content checks resolve against the real
        # root so internal links stay allowed.
        self._resolved_root = skill_path.resolve(strict=False)
        self.allow_external_skill_links = allow_external_skill_links
        if not self.skill_md.exists():
            raise FileNotFoundError(f"SKILL.md not found in {skill_path}")
        if not allow_external_skill_links:
            # SKILL.md reached through a link to outside the root is refused
            # here, before any frontmatter read follows the link.
            if not self.skill_md.resolve(strict=False).is_relative_to(self._resolved_root):
                raise ValueError(
                    f"SKILL.md resolves outside the skill root {self._resolved_root}; "
                    "refusing to read/install it (pass --allow-external-skill-links to allow external links)"
                )

    def _check_source_within_root(self, path: Path) -> None:
        """Reject source paths resolving outside the resolved skill root.

        Applied in content hashing/size paths as well as at copy time, so
        hashing never reads outside the declared skill tree before install
        gets a chance to refuse. ``--allow-external-skill-links`` opts out
        for monorepo layouts that link to shared sibling directories.
        """
        if self.allow_external_skill_links:
            return
        resolved = path.resolve(strict=False)
        if not resolved.is_relative_to(self._resolved_root):
            raise ValueError(
                f"Skill path {path} resolves outside the skill root {self._resolved_root}; "
                "refusing to read/install it (pass --allow-external-skill-links to allow external links)"
            )

    @staticmethod
    def _assert_dest_within(workspace: Path, dest: Path) -> None:
        root = workspace.resolve()
        resolved = dest.resolve(strict=False)
        if not resolved.is_relative_to(root):
            raise ValueError(f"Refusing to install skill outside the workspace: {dest} resolves to {resolved}")

    def audit_counts(self) -> dict[str, int]:
        """Counts of symlinks, executables, and binary files in content.

        Surfaced by ``validate``/``doctor`` so operators see what a skill
        tree brings before a run. Never raises for external links: it
        reports them instead.
        """
        counts = {"symlinks": 0, "external_links": 0, "executables": 0, "binaries": 0}
        files, _dirs, symlink_dirs = self._walk_content(validate=False)

        def note_link(path: Path) -> None:
            counts["symlinks"] += 1
            if not path.resolve(strict=False).is_relative_to(self._resolved_root):
                counts["external_links"] += 1

        for path in symlink_dirs:
            note_link(path)
        for path in files:
            if path.is_symlink():
                note_link(path)
            try:
                if path.stat().st_mode & 0o111:
                    counts["executables"] += 1
            except OSError:
                continue
            try:
                with path.open("rb") as handle:
                    head = handle.read(8192)
            except OSError:
                continue
            if b"\0" in head:
                counts["binaries"] += 1
        return counts

    def _frontmatter(self) -> tuple[dict | None, list[str]]:
        text = self.skill_md.read_text()
        if not text.startswith("---"):
            return None, ["SKILL.md has no YAML frontmatter block (must start with '---')"]
        parts = text.split("---", 2)
        if len(parts) < 3:
            return None, ["SKILL.md frontmatter is not closed with '---'"]
        try:
            data = yaml.safe_load(parts[1])
        except yaml.YAMLError as e:
            return None, [f"SKILL.md frontmatter is not valid YAML: {e}"]
        if not isinstance(data, dict):
            return None, ["SKILL.md frontmatter is not a YAML mapping"]
        return data, []

    def frontmatter_problems(self) -> list[str]:
        """Return blocking problems with the SKILL.md frontmatter.

        Empty list means the frontmatter is usable. Agents rely on ``name``
        and ``description`` to decide when to trigger a skill, so missing
        fields cause silent misbehavior rather than errors. A name that
        differs from the directory name is only a warning (see
        :meth:`frontmatter_warnings`).
        """
        data, errors = self._frontmatter()
        if errors:
            return errors
        assert data is not None
        problems = []
        for field in ("name", "description"):
            if not data.get(field):
                problems.append(f"SKILL.md frontmatter is missing '{field}'")
        return problems

    def frontmatter_warnings(self) -> list[str]:
        """Return non-blocking frontmatter issues (shown as warnings)."""
        data, errors = self._frontmatter()
        if errors or data is None:
            return []
        if data.get("name") and data["name"] != self.skill_name:
            return [
                f"SKILL.md frontmatter name '{data['name']}' does not match skill directory name '{self.skill_name}'"
            ]
        return []

    def frontmatter_name(self) -> str:
        """Return the skill name agents see, falling back to the directory name."""
        data, errors = self._frontmatter()
        if errors or not data:
            return self.skill_name
        return str(data.get("name") or self.skill_name)

    def content_hash(self) -> str:
        """Hash SKILL.md and bundled resources that are installed with it."""
        digest = hashlib.sha256()
        for path in self._content_files():
            rel = path.relative_to(self.skill_path).as_posix()
            digest.update(rel.encode("utf-8"))
            digest.update(b"\0")
            digest.update(path.read_bytes())
            digest.update(b"\0")
        return digest.hexdigest()

    def size_metrics(self) -> dict:
        """Return compact size metadata for the installed skill payload.

        This intentionally excludes ``evals/`` and cache directories just like
        ``content_hash``: the metric is about what can affect agent behavior
        after the skill is installed, not development fixtures.
        """
        files = []
        total_bytes = 0
        total_words = 0
        for path in self._content_files():
            rel = path.relative_to(self.skill_path).as_posix()
            data = path.read_bytes()
            text = data.decode("utf-8", errors="ignore")
            words = len(re.findall(r"\b\S+\b", text))
            digest = hashlib.sha256(data).hexdigest()
            files.append({"path": rel, "bytes": len(data), "words": words, "sha256": digest})
            total_bytes += len(data)
            total_words += words

        skill_text = self.skill_md.read_text(encoding="utf-8")
        body_text = self._skill_body(skill_text)
        return {
            "files": len(files),
            "bytes": total_bytes,
            "words": total_words,
            "skill_md": {
                "bytes": len(skill_text.encode("utf-8")),
                "words": len(re.findall(r"\b\S+\b", skill_text)),
                "body_words": len(re.findall(r"\b\S+\b", body_text)),
            },
            "content_files": files,
        }

    @staticmethod
    def _skill_body(text: str) -> str:
        if not text.startswith("---"):
            return text
        parts = text.split("---", 2)
        if len(parts) < 3:
            return text
        return parts[2].strip()

    _IGNORED_DIRS = {"evals", "__pycache__", ".git"}

    def _walk_content(self, validate: bool = True) -> tuple[list[Path], list[Path], list[Path]]:
        """Walk exactly the set install will copy: (files, dirs, symlink_dirs).

        Ignored directory names are pruned at any depth (matching install),
        symlinked directories are followed (with an ancestor cycle guard),
        and every entered path is source-checked when ``validate`` — so
        the hashed/audited set cannot diverge from the installed set.
        Non-regular files (fifos, sockets, devices) are skipped.
        """
        files: list[Path] = []
        dirs: list[Path] = []
        symlink_dirs: list[Path] = []

        def visit(logical_dir: Path, ancestors: frozenset[Path]) -> None:
            try:
                entries = sorted(logical_dir.iterdir(), key=lambda p: p.name)
            except OSError:
                return
            for entry in entries:
                try:
                    is_dir = entry.is_dir()
                except OSError:
                    continue
                if is_dir:
                    if entry.name in self._IGNORED_DIRS:
                        continue
                    if validate:
                        self._check_source_within_root(entry)
                    if entry.is_symlink():
                        symlink_dirs.append(entry)
                    resolved = entry.resolve(strict=False)
                    if resolved in ancestors:
                        continue
                    dirs.append(entry)
                    visit(entry, ancestors | {resolved})
                else:
                    if not entry.is_file():
                        continue
                    if validate:
                        self._check_source_within_root(entry)
                    files.append(entry)

        visit(self.skill_path, frozenset({self._resolved_root}))
        return files, dirs, symlink_dirs

    def _content_files(self, validate: bool = True) -> list[Path]:
        files, _dirs, _link_dirs = self._walk_content(validate=validate)
        return sorted(files, key=lambda p: p.relative_to(self.skill_path).as_posix())

    def _content_dirs(self, validate: bool = True) -> list[Path]:
        _files, dirs, _link_dirs = self._walk_content(validate=validate)
        return sorted(dirs, key=lambda p: p.relative_to(self.skill_path).as_posix())

    def install_targets(self, workspace: Path, agent_type: AgentType) -> list[Path]:
        """Directories this install would write, primary target first."""
        return [workspace / target_dir / self.skill_name for target_dir in SKILL_PATHS[agent_type]]

    def install(self, workspace: Path, agent_type: AgentType) -> Path:
        installed_to = None
        # Copy exactly the walked content set (files + dirs), file by file:
        # the hashed set and the installed set are the same by construction,
        # ignored dirs are pruned at any depth, and symlinked source dirs
        # contribute their files (already source-checked) as regular copies.
        content_files = self._content_files()
        content_dirs = self._content_dirs()

        for dest_base in self.install_targets(workspace, agent_type):
            self._assert_dest_within(workspace, dest_base)
            dest_base.mkdir(parents=True, exist_ok=True)
            self._assert_dest_within(workspace, dest_base)

            for src_dir in content_dirs:
                dest_dir = dest_base / src_dir.relative_to(self.skill_path)
                self._assert_dest_within(workspace, dest_dir)
                dest_dir.mkdir(parents=True, exist_ok=True)
                self._assert_dest_within(workspace, dest_dir)

            for src_file in content_files:
                dest_file = dest_base / src_file.relative_to(self.skill_path)
                self._assert_dest_within(workspace, dest_file)
                dest_file.parent.mkdir(parents=True, exist_ok=True)
                self._assert_dest_within(workspace, dest_file)
                shutil.copy2(src_file, dest_file)

            if installed_to is None:
                installed_to = dest_base

        if installed_to is None:
            raise ValueError(f"No skill paths configured for {agent_type}")

        return installed_to

    def uninstall(self, workspace: Path, agent_type: AgentType) -> None:
        for target_dir in SKILL_PATHS[agent_type]:
            dest_base = workspace / target_dir / self.skill_name
            if dest_base.exists():
                shutil.rmtree(dest_base)

            parent = dest_base.parent
            if parent.exists() and not any(parent.iterdir()):
                parent.rmdir()
