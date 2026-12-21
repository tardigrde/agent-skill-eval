"""Deterministic graders for workspace files, git state, commands, and snapshots."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Optional

from agent_skill_eval.git_state import capture_git_state, github_repo_slug, safe_git_env, state_diff
from agent_skill_eval.graders.registry import (
    _coerce_structured_assertion,
    _load_state,
    _resolve_workspace_path,
    _snapshot_evidence_source,
    assertion_text,
    classify_assertion,
    resolve_assertion_id,
)
from agent_skill_eval.models import (
    AssertionResult,
    AssertionSpec,
    GitStateSnapshot,
    StructuredAssertion,
)
from agent_skill_eval.redaction import _SENSITIVE_NAME_RE


def _get_fetch_pr_fn() -> Callable[..., dict[str, Any] | None]:
    pkg = sys.modules.get("agent_skill_eval.graders")
    fn = getattr(pkg, "_fetch_pr_for_branch", None) if pkg is not None else None
    if callable(fn):
        return fn
    return _fetch_pr_for_branch


def _is_open_pr_state(state: Optional[str]) -> bool:
    """True if a PR state string represents an open PR.

    ``gh pr list --state all`` returns PRs with state ``OPEN``, ``CLOSED``,
    or ``MERGED``. A missing/empty state is treated as not-open so we never
    falsely satisfy a PR-created assertion on a stale or partial snapshot.
    """
    if not state:
        return False
    return str(state).upper() == "OPEN"


def _fetch_pr_for_branch(branch: str, source_repo: str) -> Optional[dict]:
    """Look up a PR for ``branch`` in ``source_repo`` via ``gh pr view``.

    Returns the parsed JSON dict on success, or ``None`` if ``gh`` is not
    available, the repo is not configured, the PR is not found, or the
    output cannot be parsed. Never raises.
    """
    if not source_repo or not branch:
        return None
    slug = github_repo_slug(source_repo)
    if not slug:
        return None
    try:
        result = subprocess.run(
            [
                "gh",
                "pr",
                "view",
                branch,
                "--repo",
                slug,
                "--json",
                "number,headRefName,baseRefName,url,state",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )
    except (subprocess.SubprocessError, FileNotFoundError, OSError):
        return None
    if result.returncode != 0 or not result.stdout.strip():
        return None
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError:
        return None


class DeterministicGrader:
    """Grades assertions against the *delta* caused by the agent during a run.

    Prefers persisted pre/post git state snapshots (``pre_state.json``,
    ``post_state.json``) written by the runner so that regrading works even
    after the workspace is deleted. Falls back to capturing live state from
    the workspace when snapshots are missing.
    """

    def __init__(
        self,
        pre_state: GitStateSnapshot | None = None,
        post_state: GitStateSnapshot | None = None,
        snapshot: dict | None = None,
        *,
        allow_host_exec: bool = False,
        run_as_unprivileged: bool = False,
        verifier_files_dir: Path | None = None,
    ):
        self.pre_state = pre_state
        self.post_state = post_state
        # Loaded regrade snapshot (snapshot.load_snapshot result) or None
        # for live grading. In snapshot mode no live git/gh is consulted
        # and missing evidence is skipped, never passed or failed.
        self.snapshot = snapshot
        self.allow_host_exec = allow_host_exec
        self.run_as_unprivileged = run_as_unprivileged
        self.verifier_files_dir = verifier_files_dir

    # -- snapshot accessors -------------------------------------------------
    def _snap_manifest(self) -> dict:
        return (self.snapshot or {}).get("manifest") or {}

    def _snap_text(self, rel: str) -> tuple[str | None, str | None]:
        """(text, skip_reason): captured content for rel, or why unavailable."""
        if Path(rel).is_absolute() or ".." in Path(rel).parts:
            return None, "outside_workspace"
        captured = {f["path"]: f for f in self._snap_manifest().get("files", [])}
        if rel in captured:
            files_root = (self.snapshot["dir"] / "files").resolve(strict=False)  # type: ignore[index]
            path = self.snapshot["dir"] / "files" / rel  # type: ignore[index]
            if not path.resolve(strict=False).is_relative_to(files_root):
                return None, "outside_workspace"
            try:
                return path.read_text(encoding="utf-8", errors="replace"), None
            except OSError:
                return None, "missing"
        skipped = {s["path"]: s["reason"] for s in self._snap_manifest().get("skipped", [])}
        return None, skipped.get(rel, "not_captured")

    def _snap_listing_map(self, which: str) -> dict[str, dict]:
        listing = (self.snapshot or {}).get("listing") or {}
        return {e["path"]: e for e in listing.get(which, []) if isinstance(e, dict) and "path" in e}

    def _snap_listing_truncated(self, which: str) -> bool:
        listing = (self.snapshot or {}).get("listing") or {}
        return bool(listing.get(f"{which}_truncated"))

    def _snap_skipped_result(self, text: str, method: str, reason: str) -> AssertionResult:
        return AssertionResult(
            text=text,
            passed=False,
            evidence=f"Snapshot evidence unavailable ({reason}); assertion skipped, not failed",
            method=method,
            skipped=True,
            evidence_source="snapshot",
        )

    def _snap_structured_skipped(self, assertion: StructuredAssertion, reason: str) -> AssertionResult:
        return self._snap_skipped_result(assertion_text(assertion), f"structured:{assertion.type}", reason)

    def _snap_no_log_evidence(self, output_dir: Path, agent_output: str = "") -> bool:
        """True in snapshot mode when no persisted log evidence exists at all."""
        if self.snapshot is None:
            return False
        if agent_output.strip():
            return False
        return not any((output_dir / name).exists() for name in ("stdout.log", "stderr.log"))

    def _snap_path_error(self, assertion: StructuredAssertion) -> AssertionResult | None:
        if not assertion.path:
            return self._structured_result(assertion, False, "Structured assertion requires 'path'")
        rel = Path(assertion.path)
        if rel.is_absolute() or ".." in rel.parts:
            return self._structured_result(assertion, False, f"Path must be relative and stay inside workspace: {rel}")
        return None

    def grade(
        self,
        assertions: list[AssertionSpec],
        output_dir: Path,
        agent_output: str,
        workspace: Path | None = None,
        should_trigger: bool = True,
    ) -> list[AssertionResult]:
        pre, post = self._resolve_states(output_dir, workspace)
        self.pre_state = pre
        self.post_state = post
        diff = state_diff(pre, post) if pre and post else {}

        results = []
        for index, assertion in enumerate(assertions):
            result = self._check_assertion(assertion, output_dir, agent_output, workspace, should_trigger, diff)
            if not result.assertion_id:
                result.assertion_id = resolve_assertion_id(assertion, index)
            results.append(result)
        if self.snapshot is not None:
            for result in results:
                if result.evidence_source == "live" and not result.skipped:
                    if "agent output" in result.evidence.lower() or result.evidence == "Output is valid JSON":
                        result.evidence_source = "log"
                    else:
                        result.evidence_source = _snapshot_evidence_source(result.method)
        return results

    def check_one(
        self,
        assertion: AssertionSpec,
        output_dir: Path,
        agent_output: str,
        workspace: Path | None = None,
        should_trigger: bool = True,
    ) -> AssertionResult:
        """Grade one assertion against the current pre/post state.

        Used by the Harbor verifier, which grades a filtered subset of
        assertions and needs the same routing as a normal run.
        """
        pre, post = self._resolve_states(output_dir, workspace)
        self.pre_state = pre
        self.post_state = post
        diff = state_diff(pre, post) if pre and post else {}
        return self._check_assertion(assertion, output_dir, agent_output, workspace, should_trigger, diff)

    def _resolve_states(
        self, output_dir: Path, workspace: Path | None
    ) -> tuple[Optional[GitStateSnapshot], Optional[GitStateSnapshot]]:
        if self.pre_state is not None and self.post_state is not None:
            return self.pre_state, self.post_state

        pre_path = output_dir / "pre_state.json"
        post_path = output_dir / "post_state.json"
        pre = _load_state(pre_path)
        post = _load_state(post_path)

        if pre is not None and post is not None:
            return pre, post

        if self.snapshot is not None:
            # Snapshot mode never captures live git state.
            return pre, post

        if workspace is None:
            workspace = self._resolve_workspace(output_dir, None)

        try:
            captured = capture_git_state(workspace)
        except Exception:
            return pre, post

        return pre or GitStateSnapshot(), captured

    def _check_assertion(
        self,
        assertion: AssertionSpec,
        output_dir: Path,
        agent_output: str,
        workspace: Path | None,
        should_trigger: bool,
        diff: dict,
    ) -> AssertionResult:
        structured = _coerce_structured_assertion(assertion)
        if structured is not None:
            return self._check_structured_assertion(structured, output_dir, agent_output, workspace)

        method = classify_assertion(assertion)

        if (
            self.snapshot is not None
            and method in {"git-branch", "git-commit", "pushed", "pr-created"}
            and (self.pre_state is None or self.post_state is None)
        ):
            # No recorded states: evidence unavailable, skip (never fabricate).
            return AssertionResult(
                text=assertion_text(assertion),
                passed=False,
                evidence="Snapshot git-state evidence unavailable; assertion skipped, not failed",
                method=method,
                skipped=True,
                evidence_source="git-state",
            )

        text = assertion_text(assertion)
        if method == "git-branch":
            return self._check_git_branch(text, diff, should_trigger)
        if method == "git-commit":
            return self._check_git_commit(text, diff, should_trigger)
        if method == "pushed":
            return self._check_pushed(text, diff, agent_output, should_trigger)
        if method == "pr-created":
            return self._check_pr_created(text, diff, agent_output, should_trigger, output_dir)
        if method == "file-exists":
            return self._check_file_exists(text, output_dir, workspace)
        if method == "command-ran":
            return self._check_command_ran(text, output_dir)
        if method == "content-contains":
            return self._check_content_contains(text, agent_output)
        if method == "valid-json":
            return self._check_valid_json(text, output_dir, agent_output, workspace)

        return AssertionResult(
            text=assertion_text(assertion),
            passed=False,
            evidence=f"Could not deterministically check: {assertion_text(assertion)}",
            method="unknown",
        )

    def _check_structured_assertion(
        self,
        assertion: StructuredAssertion,
        output_dir: Path,
        agent_output: str,
        workspace: Path | None,
    ) -> AssertionResult:
        if assertion.type == "file_exists":
            return self._check_structured_file_exists(assertion, output_dir, workspace, expected=True)
        if assertion.type == "file_not_exists":
            return self._check_structured_file_exists(assertion, output_dir, workspace, expected=False)
        if assertion.type == "file_contains":
            return self._check_structured_file_contains(assertion, output_dir, agent_output, workspace, expected=True)
        if assertion.type == "file_not_contains":
            return self._check_structured_file_contains(assertion, output_dir, agent_output, workspace, expected=False)
        if assertion.type == "file_unchanged":
            return self._check_structured_file_unchanged(assertion, output_dir, workspace)
        if assertion.type == "command_ran":
            return self._check_structured_command(assertion, output_dir, expected=True)
        if assertion.type == "command_not_ran":
            return self._check_structured_command(assertion, output_dir, expected=False)
        if assertion.type == "command_passes":
            return self._check_structured_command_passes(assertion, output_dir, workspace)
        if assertion.type == "tests_pass":
            return self._check_structured_tests_pass(assertion, output_dir, agent_output)
        if assertion.type == "git_clean":
            return self._check_structured_git_clean(assertion, output_dir, workspace)
        if assertion.type == "json_path":
            return self._check_structured_json_path(assertion, output_dir, agent_output, workspace, expected=True)
        if assertion.type == "json_path_not_exists":
            return self._check_structured_json_path(assertion, output_dir, agent_output, workspace, expected=False)
        if assertion.type in {
            "no_new_branch",
            "no_new_commit",
            "no_push",
            "no_pr_created",
            "workspace_unchanged",
        }:
            return self._check_structured_negative(assertion, output_dir, workspace)

        return AssertionResult(
            text=assertion_text(assertion),
            passed=False,
            evidence=f"Unknown structured assertion type: {assertion.type}",
            method=f"structured:{assertion.type}",
        )

    def _check_structured_command_passes(
        self,
        assertion: StructuredAssertion,
        output_dir: Path,
        workspace: Path | None,
    ) -> AssertionResult:
        if not assertion.command or not assertion.command.strip():
            return self._structured_result(assertion, False, "command_passes requires a non-empty 'command'")
        if self.snapshot is not None:
            return self._snap_structured_skipped(assertion, "command_exec_disabled_in_snapshot")
        if not self.allow_host_exec:
            return AssertionResult(
                text=assertion_text(assertion),
                passed=False,
                evidence=(
                    "command_passes skipped on native backend without --allow-host-exec "
                    "(pass --allow-host-exec or run with --backend harbor)"
                ),
                method="structured:command_passes",
                skipped=True,
            )

        ws = self._resolve_workspace(output_dir, workspace)
        if not ws.exists():
            return self._structured_result(assertion, False, "Workspace not available")

        run_cwd = ws
        if assertion.cwd:
            rel_cwd = Path(assertion.cwd)
            if rel_cwd.is_absolute() or ".." in rel_cwd.parts:
                return self._structured_result(
                    assertion, False, f"command_passes cwd must stay inside workspace: {assertion.cwd}"
                )
            run_cwd = (ws / rel_cwd).resolve(strict=False)
            if not run_cwd.is_relative_to(ws.resolve(strict=False)) or not run_cwd.exists():
                return self._structured_result(
                    assertion, False, f"command_passes cwd does not exist inside workspace: {assertion.cwd}"
                )

        cmd_env = os.environ.copy()
        for env_key in list(cmd_env.keys()):
            if _SENSITIVE_NAME_RE.search(env_key) or (
                env_key.lower() in ("http_proxy", "https_proxy") and "@" in cmd_env[env_key]
            ):
                cmd_env.pop(env_key, None)
        cmd_env["PYTHONDONTWRITEBYTECODE"] = "1"
        if self.verifier_files_dir is not None and self.verifier_files_dir.exists():
            cmd_env["ASE_VERIFIER_FILES"] = str(self.verifier_files_dir)

        run_kwargs: dict[str, Any] = {}
        if self.run_as_unprivileged:
            # Allow git commands run as unprivileged user to inspect root-owned
            # container workspaces and /srv/origin.git without dubious-ownership errors.
            try:
                existing_count = int(cmd_env.get("GIT_CONFIG_COUNT", "0"))
            except ValueError:
                existing_count = 0
            cmd_env[f"GIT_CONFIG_KEY_{existing_count}"] = "safe.directory"
            cmd_env[f"GIT_CONFIG_VALUE_{existing_count}"] = "*"
            cmd_env["GIT_CONFIG_COUNT"] = str(existing_count + 1)
            if hasattr(os, "geteuid") and os.geteuid() == 0:
                try:
                    import pwd

                    pw = pwd.getpwnam("nobody")
                    run_kwargs["user"] = pw.pw_uid
                    run_kwargs["group"] = pw.pw_gid
                    run_kwargs["extra_groups"] = []
                except (ImportError, KeyError):
                    pass

        timeout = assertion.timeout or 60
        try:
            proc = subprocess.run(
                assertion.command,
                shell=True,  # noqa: S602
                cwd=run_cwd,
                timeout=timeout,
                capture_output=True,
                text=True,
                check=False,
                env=cmd_env,
                **run_kwargs,
            )
        except subprocess.TimeoutExpired:
            return self._structured_result(assertion, False, f"Command timed out after {timeout}s")
        except OSError as exc:
            return self._structured_result(assertion, False, f"Could not execute command: {exc}")

        combined = "\n".join(part for part in (proc.stdout.strip(), proc.stderr.strip()) if part).strip()
        tail = combined[-800:] if len(combined) > 800 else combined
        expected_rc = assertion.expected_exit_code
        passed = proc.returncode == expected_rc
        evidence = f"exit={proc.returncode} (expected {expected_rc})"
        if tail:
            evidence += f": {tail}"
        return self._structured_result(assertion, passed, evidence)

    def _check_structured_negative(
        self,
        assertion: StructuredAssertion,
        output_dir: Path,
        workspace: Path | None,
    ) -> AssertionResult:
        if self.pre_state is None or self.post_state is None:
            if self.snapshot is not None:
                res = self._snap_structured_skipped(assertion, "git_state_unavailable")
                res.evidence_source = "git-state"
                return res
            if assertion.type == "workspace_unchanged":
                return self._check_structured_git_clean(assertion, output_dir, workspace)
            return self._structured_result(assertion, False, "Git pre/post state unavailable")

        diff = state_diff(self.pre_state, self.post_state)
        ev_source = "git-state" if self.snapshot is not None else "live"

        def _make(passed: bool, evidence: str) -> AssertionResult:
            r = self._structured_result(assertion, passed, evidence)
            r.evidence_source = ev_source
            return r

        if assertion.type == "no_new_branch":
            new_branches = diff.get("new_branches") or []
            if new_branches:
                return _make(False, f"Unexpected new branch(es) created: {new_branches}")
            return _make(True, "No new branch was created")

        if assertion.type == "no_new_commit":
            new_shas = diff.get("new_commit_shas") or []
            new_commits = diff.get("new_commits") or []
            if new_shas or new_commits:
                return _make(False, f"Unexpected new commit(s) created: {new_shas or new_commits}")
            return _make(True, "No new commit was created")

        if assertion.type == "no_push":
            new_remote = diff.get("new_remote_branches") or []
            updated_remote = diff.get("updated_remote_branches") or []
            if new_remote or updated_remote:
                return _make(
                    False,
                    f"Unexpected push detected (new={new_remote}, updated={updated_remote})",
                )
            return _make(True, "No branch was pushed to remote")

        if assertion.type == "no_pr_created":
            new_prs = diff.get("new_open_prs") or diff.get("new_prs") or []
            if new_prs:
                return _make(False, f"Unexpected PR(s) created: {[p.get('number') for p in new_prs]}")
            return _make(True, "No PR was created")

        new_shas = diff.get("new_commit_shas") or []
        new_commits = diff.get("new_commits") or []
        porcelain_changed = sorted(self.post_state.status_porcelain) != sorted(self.pre_state.status_porcelain)
        if new_shas or new_commits or porcelain_changed:
            return _make(
                False,
                f"Workspace changed (new_commits={len(new_shas or new_commits)}, "
                f"porcelain_changed={porcelain_changed})",
            )
        return _make(True, "Workspace unchanged vs pre-run state")

    def _resolve_workspace(self, output_dir: Path, workspace: Path | None) -> Path:
        return _resolve_workspace_path(output_dir, workspace)

    def _invert(self, should_trigger: bool) -> bool:
        """For negative controls, branch/commit/push/pr assertions are inverted."""
        return not should_trigger

    def _source_repo_from_meta(self, output_dir: Path | None) -> Optional[str]:
        """Read ``source_repo`` from ``run_meta.json`` adjacent to ``outputs/``.

        Returns ``None`` when no metadata is available or the field is unset.
        The grader uses this to optionally corroborate PR checks via
        ``gh pr view <branch>`` for a real-time validation pass.
        """
        if output_dir is None:
            return None
        meta_path = output_dir.parent / "run_meta.json"
        if not meta_path.exists():
            return None
        try:
            data = json.loads(meta_path.read_text())
        except (json.JSONDecodeError, OSError, ValueError):
            return None
        repo = data.get("source_repo")
        return str(repo) if repo else None

    def _structured_result(
        self,
        assertion: StructuredAssertion,
        passed: bool,
        evidence: str,
    ) -> AssertionResult:
        return AssertionResult(
            text=assertion_text(assertion),
            passed=passed,
            evidence=evidence,
            method=f"structured:{assertion.type}",
        )

    def _snap_structured_result(self, assertion: StructuredAssertion, passed: bool, evidence: str) -> AssertionResult:
        result = self._structured_result(assertion, passed, evidence)
        result.evidence_source = "snapshot"
        return result

    def _structured_workspace_path(
        self, assertion: StructuredAssertion, output_dir: Path, workspace: Path | None
    ) -> tuple[Path | None, Path | None, AssertionResult | None]:
        if not assertion.path:
            return None, None, self._structured_result(assertion, False, "Structured assertion requires 'path'")
        rel = Path(assertion.path)
        if rel.is_absolute() or ".." in rel.parts:
            return (
                None,
                None,
                self._structured_result(assertion, False, f"Path must be relative and stay inside workspace: {rel}"),
            )
        ws = self._resolve_workspace(output_dir, workspace)
        if not ws.exists():
            return None, None, self._structured_result(assertion, False, "Workspace not available")
        ws_root = ws.resolve(strict=False)
        target = ws / rel
        # Reject symlinks at any component along rel, or targets resolving outside ws.
        cur = ws
        for part in rel.parts:
            cur = cur / part
            if cur.is_symlink():
                return (
                    None,
                    None,
                    self._structured_result(
                        assertion, False, f"Symlink path not permitted inside workspace: {assertion.path}"
                    ),
                )
        if not target.resolve(strict=False).is_relative_to(ws_root):
            return (
                None,
                None,
                self._structured_result(assertion, False, f"Path escapes workspace root: {assertion.path}"),
            )
        return ws, target, None

    def _combined_logs(self, output_dir: Path, agent_output: str = "") -> str:
        chunks = [agent_output]
        for name in ("stdout.log", "stderr.log"):
            path = output_dir / name
            if path.exists():
                chunks.append(path.read_text(errors="replace"))
        return "\n".join(chunks)

    @staticmethod
    def _commands_from_event(event: object) -> list[str]:
        """Extract commands/tool calls from one parsed log event.

        Only structured tool/command records are read (never free-text
        output), so skill instructions echoed into the log cannot look like a
        command that actually ran.
        """
        if not isinstance(event, dict):
            return []

        containers: list[dict] = [event]
        item = event.get("item")
        if isinstance(item, dict):
            containers.append(item)
        part = event.get("part")
        if isinstance(part, dict):
            containers.append(part)

        found: list[str] = []
        for obj in containers:
            if obj.get("type") == "command_execution" and obj.get("command"):
                found.append(str(obj["command"]))

            tool_name = obj.get("tool_name") or obj.get("name")
            if obj.get("type") in {"tool_call", "mcp_tool_call", "function_call"} and tool_name:
                found.append(str(tool_name))

            # OpenCode: {"type": "tool_use", "part": {"tool": "bash",
            # "state": {"input": {"command": "..."}}}} (older builds put the
            # input directly on the part).
            if event.get("type") == "tool_use" or obj.get("type") in {"tool", "tool_use"}:
                tool = obj.get("tool") or obj.get("tool_name") or obj.get("name")
                if tool:
                    found.append(str(tool))
                tool_input = obj.get("input")
                if tool_input is None and isinstance(obj.get("state"), dict):
                    tool_input = obj["state"].get("input")
                if isinstance(tool_input, dict):
                    for key in ("command", "cmd", "filePath", "file_path", "path", "pattern", "url"):
                        value = tool_input.get(key)
                        if isinstance(value, str) and value:
                            found.append(value)
                elif isinstance(tool_input, str) and tool_input:
                    found.append(tool_input)

        seen: set[str] = set()
        unique: list[str] = []
        for value in found:
            if value not in seen:
                seen.add(value)
                unique.append(value)
        return unique

    def _executed_commands(self, output_dir: Path) -> list[str]:
        commands: list[str] = []
        for name in ("stdout.log", "stderr.log"):
            path = output_dir / name
            if not path.exists():
                continue
            for line in path.read_text(errors="replace").splitlines():
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                commands.extend(self._commands_from_event(event))
        return commands

    def _command_found(self, output_dir: Path, command: str) -> tuple[bool, str]:
        structured_commands = self._executed_commands(output_dir)
        if structured_commands:
            command_lower = command.lower()
            for executed in structured_commands:
                if command_lower in executed.lower():
                    return True, f"Command found in structured command log: {executed}"
            return False, "Command not found in structured command logs"

        logs = self._combined_logs(output_dir).lower()
        if command.lower() in logs:
            return True, "Command found in logs (low confidence: no structured command events available)"
        return False, "Command not found in logs (no structured command events available; low confidence)"

    def _check_structured_file_exists(
        self,
        assertion: StructuredAssertion,
        output_dir: Path,
        workspace: Path | None,
        expected: bool,
    ) -> AssertionResult:
        if self.snapshot is not None:
            path_error = self._snap_path_error(assertion)
            if path_error is not None:
                return path_error
            post_map = self._snap_listing_map("post")
            exists = assertion.path in post_map
            if not exists and self._snap_listing_truncated("post"):
                return self._snap_structured_skipped(assertion, "listing_truncated")
            if exists == expected:
                verb = "exists" if expected else "does not exist"
                return self._snap_structured_result(assertion, True, f"{Path(assertion.path).name} {verb}")  # type: ignore[arg-type]
            verb = "exists" if exists else "does not exist"
            return self._snap_structured_result(assertion, False, f"{assertion.path} {verb}")
        _ws, path, error = self._structured_workspace_path(assertion, output_dir, workspace)
        if error:
            return error
        assert path is not None
        exists = path.exists()
        if exists == expected:
            verb = "exists" if expected else "does not exist"
            return self._structured_result(assertion, True, f"{path.name} {verb}")
        verb = "exists" if exists else "does not exist"
        return self._structured_result(assertion, False, f"{assertion.path} {verb}")

    def _check_structured_file_contains(
        self,
        assertion: StructuredAssertion,
        output_dir: Path,
        agent_output: str,
        workspace: Path | None,
        *,
        expected: bool,
    ) -> AssertionResult:
        if not assertion.contains:
            return self._structured_result(assertion, False, "Structured assertion requires 'contains'")

        if not assertion.path:
            found = assertion.contains.lower() in agent_output.lower()
            if found == expected:
                evidence = "Pattern found in agent output" if found else "Pattern absent from agent output"
                return self._structured_result(assertion, True, evidence)
            evidence = "Pattern found in agent output" if found else "Pattern not found in agent output"
            return self._structured_result(assertion, False, evidence)

        if self.snapshot is not None:
            path_error = self._snap_path_error(assertion)
            if path_error is not None:
                return path_error
            assert assertion.path is not None
            text, reason = self._snap_text(assertion.path)
            if text is None:
                # Explicitly skipped at capture (too_large, secret, …):
                # evidence unavailable, so skipped — never pass/fail.
                # "missing"/"not_captured" fall through to the
                # deleted-vs-unavailable split below (a file the agent
                # deleted is a decisive absence, not missing evidence).
                if reason not in (None, "not_captured", "missing"):
                    return self._snap_structured_skipped(assertion, reason)
                # A file absent from the post listing was deleted by the
                # agent: for file_not_contains that is decisive (absent),
                # for file_contains it is a real failure, not missing evidence.
                post_map = self._snap_listing_map("post")
                if assertion.path not in post_map and not self._snap_listing_truncated("post"):
                    if expected:
                        return self._snap_structured_result(assertion, False, f"File not found: {assertion.path}")
                    return self._snap_structured_result(assertion, True, f"Pattern absent from {assertion.path}")
                return self._snap_structured_skipped(assertion, reason or "not_captured")
            found = assertion.contains.lower() in text.lower()
            if found == expected:
                evidence = f"Pattern found in {assertion.path}" if found else f"Pattern absent from {assertion.path}"
                return self._snap_structured_result(assertion, True, evidence)
            evidence = f"Pattern found in {assertion.path}" if found else f"Pattern not found in {assertion.path}"
            return self._snap_structured_result(assertion, False, evidence)

        _ws, path, error = self._structured_workspace_path(assertion, output_dir, workspace)
        if error:
            return error
        assert path is not None
        if not path.exists():
            return self._structured_result(assertion, False, f"File not found: {assertion.path}")
        try:
            content = path.read_text(errors="replace")
        except OSError as e:
            return self._structured_result(assertion, False, f"Could not read {assertion.path}: {e}")
        found = assertion.contains.lower() in content.lower()
        if found == expected:
            evidence = f"Pattern found in {assertion.path}" if found else f"Pattern absent from {assertion.path}"
            return self._structured_result(assertion, True, evidence)
        evidence = f"Pattern found in {assertion.path}" if found else f"Pattern not found in {assertion.path}"
        return self._structured_result(assertion, False, evidence)

    def _check_structured_file_unchanged(
        self,
        assertion: StructuredAssertion,
        output_dir: Path,
        workspace: Path | None,
    ) -> AssertionResult:
        if self.snapshot is not None:
            path_error = self._snap_path_error(assertion)
            if path_error is not None:
                return path_error
            assert assertion.path is not None
            pre_entry = self._snap_listing_map("pre").get(assertion.path)
            post_entry = self._snap_listing_map("post").get(assertion.path)
            if pre_entry is None or post_entry is None:
                if self._snap_listing_truncated("pre") or self._snap_listing_truncated("post"):
                    return self._snap_structured_skipped(assertion, "listing_truncated")
                # Absent on exactly one side means created/deleted: changed.
                if (pre_entry is None) != (post_entry is None):
                    return self._snap_structured_result(
                        assertion, False, f"Change detected for {assertion.path} (created or deleted)"
                    )
                return self._snap_structured_skipped(assertion, "not_in_listing")
            if pre_entry == post_entry:
                return self._snap_structured_result(assertion, True, f"No change detected for {assertion.path}")
            pre_sha, post_sha = pre_entry.get("sha256"), post_entry.get("sha256")
            if pre_entry.get("size") != post_entry.get("size"):
                return self._snap_structured_result(assertion, False, f"Content changed for {assertion.path}")
            if pre_entry.get("type") == "symlink" and pre_entry.get("target") != post_entry.get("target"):
                return self._snap_structured_result(assertion, False, f"Content changed for {assertion.path}")
            if pre_sha and post_sha:
                if pre_sha == post_sha:
                    return self._snap_structured_result(assertion, True, f"No change detected for {assertion.path}")
                return self._snap_structured_result(assertion, False, f"Content changed for {assertion.path}")
            return self._snap_structured_skipped(assertion, "hash_unavailable")
        ws, path, error = self._structured_workspace_path(assertion, output_dir, workspace)
        if error:
            return error
        assert ws is not None and path is not None and assertion.path is not None

        status = subprocess.run(
            ["git", "status", "--porcelain", "--", assertion.path],
            cwd=ws,
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
            env=safe_git_env(ws),
        )
        if status.returncode == 0 and status.stdout.strip():
            return self._structured_result(assertion, False, f"Uncommitted change detected: {status.stdout.strip()}")

        if self.pre_state and self.post_state and self.pre_state.head_sha and self.post_state.head_sha:
            diff = subprocess.run(
                [
                    "git",
                    "diff",
                    "--no-ext-diff",
                    "--no-textconv",
                    "--name-only",
                    self.pre_state.head_sha,
                    self.post_state.head_sha,
                    "--",
                    assertion.path,
                ],
                cwd=ws,
                capture_output=True,
                text=True,
                check=False,
                timeout=60,
                env=safe_git_env(ws),
            )
            if diff.returncode == 0 and diff.stdout.strip():
                return self._structured_result(assertion, False, f"Committed change detected: {diff.stdout.strip()}")

        return self._structured_result(assertion, True, f"No change detected for {assertion.path}")

    def _check_structured_command(
        self, assertion: StructuredAssertion, output_dir: Path, expected: bool
    ) -> AssertionResult:
        if not assertion.command:
            return self._structured_result(assertion, False, "Structured assertion requires 'command'")
        if self._snap_no_log_evidence(output_dir):
            return self._snap_structured_skipped(assertion, "logs_unavailable")
        found, evidence = self._command_found(output_dir, assertion.command)
        if found == expected:
            return self._structured_result(assertion, True, evidence)
        return self._structured_result(assertion, False, evidence)

    def _check_structured_tests_pass(
        self, assertion: StructuredAssertion, output_dir: Path, agent_output: str
    ) -> AssertionResult:
        if self._snap_no_log_evidence(output_dir, agent_output):
            return self._snap_structured_skipped(assertion, "logs_unavailable")
        logs = self._combined_logs(output_dir, agent_output)
        logs_lower = logs.lower()
        if assertion.command and assertion.command.lower() not in logs_lower:
            return self._structured_result(assertion, False, f"Test command not found in logs: {assertion.command}")

        timing_path = output_dir.parent / "timing.json"
        if timing_path.exists():
            try:
                timing = json.loads(timing_path.read_text())
            except (json.JSONDecodeError, OSError):
                timing = {}
            if timing.get("exit_code") not in (None, 0):
                return self._structured_result(assertion, False, f"Agent exit code was {timing.get('exit_code')}")

        # Strongest evidence: a real test-run summary line ("15 passed in 0.4s",
        # "1 failed, 2 passed in 0.2s"). Judge by the LAST such summary.
        # Agent prose after the run ("0 failed (was 8 failed)") has no
        # "in <seconds>" shape and cannot create a false summary.
        summaries = [
            (m.start(), int(m.group(1) or 0), int(m.group(2) or 0), m.group(0))
            for m in re.finditer(
                r"(?:(\d+) failed(?:,\s*\d+ passed)?|(\d+) passed) in \d+(?:\.\d+)?s",
                logs_lower,
            )
        ]
        if summaries:
            _pos, failed_count, passed_count, summary_text = max(summaries)
            if failed_count == 0 and passed_count > 0:
                return self._structured_result(assertion, True, f"Last test run summary: {summary_text.strip()}")
            return self._structured_result(assertion, False, f"Last test run summary: {summary_text.strip()}")

        failure_markers = (" failed", "failure", "traceback", "panic:", "error:")
        pass_markers = (
            " passed",
            "all tests passed",
            "test result: ok",
            "build succeeded",
            "tests passed",
            "ok ",
        )
        # Judge only the final test run. Agents legitimately run the suite,
        # see failures, fix, and run again; scanning the whole session log
        # would fail every fail→fix→pass workflow on the first run's markers.
        scope = logs_lower
        if assertion.command:
            starts = [m.start() for m in re.finditer(re.escape(assertion.command.lower()), logs_lower)]
            if starts:
                scope = logs_lower[starts[-1] :]
        else:
            lines = logs_lower.splitlines()
            last_fail = max(
                (i for i, line in enumerate(lines) if any(marker in line for marker in failure_markers)),
                default=-1,
            )
            if last_fail >= 0:
                if any(marker in lines[last_fail] for marker in pass_markers):
                    # Mixed summary line (e.g. "1 failed, 2 passed"): judge that line alone.
                    scope = lines[last_fail]
                else:
                    scope = "\n".join(lines[last_fail + 1 :])
        if any(marker in scope for marker in failure_markers):
            return self._structured_result(assertion, False, "Failure marker found in final test run logs")
        if any(marker in scope for marker in pass_markers):
            return self._structured_result(assertion, True, "Pass marker found in final test run logs")
        return self._structured_result(assertion, False, "No test pass marker found in logs")

    def _check_structured_git_clean(
        self, assertion: StructuredAssertion, output_dir: Path, workspace: Path | None
    ) -> AssertionResult:
        if self.snapshot is not None:
            if self.pre_state is None or self.post_state is None:
                result = self._snap_structured_skipped(assertion, "git_state_unavailable")
                result.evidence_source = "git-state"
                return result
            # Premise-dirty stays meaningful: clean means the recorded
            # post-run porcelain matches the recorded pre-run porcelain.
            result = self._structured_result(
                assertion,
                sorted(self.post_state.status_porcelain) == sorted(self.pre_state.status_porcelain),
                "",
            )
            result.evidence_source = "git-state"
            result.evidence = (
                "Workspace porcelain matches pre-run state"
                if result.passed
                else f"Workspace changed vs pre-run state: {self.post_state.status_porcelain}"
            )
            return result
        ws = self._resolve_workspace(output_dir, workspace)
        if not ws.exists():
            return self._structured_result(assertion, False, "Workspace not available")
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=ws,
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
            env=safe_git_env(ws),
        )
        if status.returncode != 0:
            return self._structured_result(assertion, False, status.stderr.strip() or "git status failed")
        if status.stdout.strip():
            return self._structured_result(assertion, False, f"Workspace dirty: {status.stdout.strip()}")
        return self._structured_result(assertion, True, "Workspace is clean")

    def _load_json_source(
        self,
        assertion: StructuredAssertion,
        output_dir: Path,
        agent_output: str,
        workspace: Path | None,
    ) -> tuple[Any, AssertionResult | None]:
        if assertion.path and self.snapshot is not None:
            path_error = self._snap_path_error(assertion)
            if path_error is not None:
                return None, path_error
            assert assertion.path is not None
            text, reason = self._snap_text(assertion.path)
            if text is None:
                return None, self._snap_structured_skipped(assertion, reason or "not_captured")
            try:
                return json.loads(text), None
            except json.JSONDecodeError as e:
                return None, self._snap_structured_result(
                    assertion, False, f"Could not parse JSON from {assertion.path}: {e}"
                )
        if assertion.path:
            _ws, path, error = self._structured_workspace_path(assertion, output_dir, workspace)
            if error:
                return None, error
            assert path is not None
            if not path.exists():
                return None, self._structured_result(assertion, False, f"File not found: {assertion.path}")
            try:
                return json.loads(path.read_text()), None
            except (json.JSONDecodeError, OSError) as e:
                return None, self._structured_result(
                    assertion, False, f"Could not parse JSON from {assertion.path}: {e}"
                )
        try:
            return json.loads(agent_output), None
        except json.JSONDecodeError as e:
            return None, self._structured_result(assertion, False, f"Could not parse agent output as JSON: {e}")

    def _check_structured_json_path(
        self,
        assertion: StructuredAssertion,
        output_dir: Path,
        agent_output: str,
        workspace: Path | None,
        *,
        expected: bool,
    ) -> AssertionResult:
        if not assertion.json_path:
            return self._structured_result(assertion, False, "Structured assertion requires 'json_path'")
        if self.snapshot is not None and assertion.path:
            # Decisive absence (mirrors file_contains): a file deleted by
            # the agent is absent evidence, not unavailable evidence.
            _text, reason = self._snap_text(assertion.path)
            if _text is None and reason in (None, "missing", "not_captured"):
                post_map = self._snap_listing_map("post")
                if assertion.path not in post_map and not self._snap_listing_truncated("post"):
                    if expected:
                        return self._snap_structured_result(assertion, False, f"File not found: {assertion.path}")
                    return self._snap_structured_result(
                        assertion, True, f"JSON path absent at {assertion.path!r} (file absent)"
                    )
        data, error = self._load_json_source(assertion, output_dir, agent_output, workspace)
        if error:
            return error

        current = data
        for part in assertion.json_path.split("."):
            if isinstance(current, list):
                try:
                    current = current[int(part)]
                except (ValueError, IndexError):
                    if not expected:
                        return self._structured_result(assertion, True, f"JSON path absent at list index {part!r}")
                    return self._structured_result(assertion, False, f"JSON path missing at list index {part!r}")
            elif isinstance(current, dict) and part in current:
                current = current[part]
            else:
                if not expected:
                    return self._structured_result(assertion, True, f"JSON path absent at {part!r}")
                return self._structured_result(assertion, False, f"JSON path missing at {part!r}")

        if not expected:
            return self._structured_result(assertion, False, f"JSON path exists with value {current!r}")
        if assertion.equals is not None and current != assertion.equals:
            return self._structured_result(
                assertion, False, f"JSON path value {current!r} != expected {assertion.equals!r}"
            )
        return self._structured_result(assertion, True, f"JSON path exists with value {current!r}")

    def _check_file_exists(self, assertion: str, output_dir: Path, workspace: Path | None = None) -> AssertionResult:
        ws = self._resolve_workspace(output_dir, workspace)

        patterns = re.findall(r"`([^`]+)`", assertion)
        if not patterns:
            patterns = re.findall(r'"([^"]+)"', assertion)
        if not patterns:
            words = assertion.split()
            for w in words:
                if "." in w and "/" not in w:
                    patterns.append(w)

        if self.snapshot is not None:
            import fnmatch as _fnmatch

            if not patterns:
                return self._snap_skipped_result(assertion, "deterministic", "no_pattern")
            post_paths = sorted(self._snap_listing_map("post").keys())
            for pattern in patterns:
                for path in post_paths:
                    if (
                        _fnmatch.fnmatchcase(path, pattern)
                        or _fnmatch.fnmatchcase(Path(path).name, pattern)
                        or path.endswith("/" + pattern)
                        or Path(path).name == pattern
                    ):
                        return AssertionResult(
                            text=assertion,
                            passed=True,
                            evidence=f"Found in snapshot listing: {path}",
                            evidence_source="snapshot",
                        )
            if self._snap_listing_truncated("post"):
                return self._snap_skipped_result(assertion, "deterministic", "listing_truncated")
            return AssertionResult(
                text=assertion,
                passed=False,
                evidence=f"File not found in snapshot listing. Searched for: {patterns}",
                evidence_source="snapshot",
            )

        if not ws.exists():
            return AssertionResult(
                text=assertion,
                passed=False,
                evidence=f"Workspace not available. Searched for: {patterns}",
            )

        ws_root = ws.resolve(strict=False)
        for pattern in patterns:
            candidates = [
                p for p in ws.rglob(pattern) if not p.is_symlink() and p.resolve(strict=False).is_relative_to(ws_root)
            ]
            if candidates:
                return AssertionResult(
                    text=assertion,
                    passed=True,
                    evidence=f"Found: {candidates[0].relative_to(ws)}",
                )

        return AssertionResult(
            text=assertion,
            passed=False,
            evidence=f"File not found in workspace. Searched for: {patterns}",
        )

    def _check_command_ran(self, assertion: str, output_dir: Path) -> AssertionResult:
        if self._snap_no_log_evidence(output_dir):
            return self._snap_skipped_result(assertion, "command-ran", "logs_unavailable")
        commands_to_check = []
        for cmd in ["npm", "git", "python", "cargo", "go", "yarn", "pnpm"]:
            if cmd in assertion.lower():
                commands_to_check.append(cmd)

        structured_commands = self._executed_commands(output_dir)
        if structured_commands:
            for cmd in commands_to_check:
                for executed in structured_commands:
                    if cmd in executed.lower():
                        return AssertionResult(
                            text=assertion,
                            passed=True,
                            evidence=f"Found '{cmd}' in structured command log",
                        )
            return AssertionResult(
                text=assertion,
                passed=False,
                evidence="Command not found in structured command logs",
            )

        for log_file in [output_dir / "stderr.log", output_dir / "stdout.log"]:
            if not log_file.exists():
                continue
            content = log_file.read_text().lower()
            for cmd in commands_to_check:
                if cmd in content:
                    return AssertionResult(
                        text=assertion,
                        passed=True,
                        # Raw logs can contain the echoed skill text or the
                        # agent's prose, so this match is weaker than a
                        # structured tool-call record.
                        evidence=f"Found '{cmd}' in {log_file.name} (low confidence: no structured command events)",
                    )

        return AssertionResult(
            text=assertion,
            passed=False,
            evidence="Command not found in logs (no structured command events; low confidence)",
        )

    def _check_content_contains(self, assertion: str, agent_output: str) -> AssertionResult:
        patterns = re.findall(r'"([^"]+)"', assertion)
        if not patterns:
            patterns = re.findall(r"`([^`]+)`", assertion)

        if not patterns:
            # No quoted/backticked pattern to search for: this is a prose
            # assertion that happens to contain "contains"/"includes".
            # Fall through to the LLM grader instead of failing it.
            return AssertionResult(
                text=assertion,
                passed=False,
                evidence=f"Could not deterministically check: {assertion}",
                method="unknown",
            )

        output_lower = agent_output.lower()
        for pattern in patterns:
            if pattern.lower() in output_lower:
                return AssertionResult(
                    text=assertion,
                    passed=True,
                    evidence=f"Found '{pattern}' in output",
                )

        return AssertionResult(
            text=assertion,
            passed=False,
            evidence=f"Pattern not found in output. Searched for: {patterns}",
        )

    def _check_valid_json(
        self, assertion: str, output_dir: Path, agent_output: str, workspace: Path | None = None
    ) -> AssertionResult:
        try:
            json.loads(agent_output)
            return AssertionResult(text=assertion, passed=True, evidence="Output is valid JSON")
        except json.JSONDecodeError:
            pass

        if self.snapshot is not None:
            for entry in self._snap_manifest().get("files", []):
                if not str(entry.get("path", "")).endswith(".json"):
                    continue
                text, _reason = self._snap_text(str(entry["path"]))
                if text is None:
                    continue
                try:
                    json.loads(text)
                    return AssertionResult(
                        text=assertion,
                        passed=True,
                        evidence=f"Found valid JSON: {entry['path']}",
                        evidence_source="snapshot",
                    )
                except json.JSONDecodeError:
                    continue
            skipped_json = [
                s for s in self._snap_manifest().get("skipped", []) if str(s.get("path", "")).endswith(".json")
            ]
            if skipped_json:
                return self._snap_skipped_result(
                    assertion, "deterministic", str(skipped_json[0].get("reason") or "not_captured")
                )
            return AssertionResult(
                text=assertion,
                passed=False,
                evidence="No valid JSON found in snapshot",
                evidence_source="snapshot",
            )

        ws = self._resolve_workspace(output_dir, workspace)
        if not ws.exists():
            return AssertionResult(text=assertion, passed=False, evidence="Workspace not available for JSON check")

        ws_root = ws.resolve(strict=False)
        for json_file in ws.rglob("*.json"):
            if json_file.is_symlink() or not json_file.resolve(strict=False).is_relative_to(ws_root):
                continue
            try:
                json.loads(json_file.read_text())
                return AssertionResult(
                    text=assertion,
                    passed=True,
                    evidence=f"Found valid JSON: {json_file.relative_to(ws)}",
                )
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue

        return AssertionResult(text=assertion, passed=False, evidence="No valid JSON found")

    def _check_git_branch(self, assertion: str, diff: dict, should_trigger: bool) -> AssertionResult:
        inverted = self._invert(should_trigger)
        new_branches = diff.get("new_branches", []) or []
        eval_branch = diff.get("eval_branch")
        current_branch = diff.get("current_branch", "")
        branch_changed = diff.get("current_branch_changed", False)

        if inverted:
            if new_branches:
                return AssertionResult(
                    text=assertion,
                    passed=False,
                    evidence=(f"Skill should not have triggered, but new branches appeared: {new_branches}"),
                )
            if branch_changed and eval_branch:
                return AssertionResult(
                    text=assertion,
                    passed=False,
                    evidence=(
                        f"Skill should not have triggered, but current branch changed to "
                        f"new eval branch {current_branch!r}"
                    ),
                )
            return AssertionResult(
                text=assertion,
                passed=True,
                evidence="No new branch was created (skill did not trigger)",
            )

        if not new_branches:
            return AssertionResult(
                text=assertion,
                passed=False,
                evidence=(
                    f"No new branch appeared in this run. current_branch={current_branch!r}; no eval-created branch."
                ),
            )
        if eval_branch is None:
            return AssertionResult(
                text=assertion,
                passed=False,
                evidence=(
                    f"New branches {new_branches} appeared, but none is the current/eval branch. "
                    f"current_branch={current_branch!r}"
                ),
            )
        return AssertionResult(
            text=assertion,
            passed=True,
            evidence=f"New eval branch created and checked out: {eval_branch}",
        )

    def _check_git_commit(self, assertion: str, diff: dict, should_trigger: bool) -> AssertionResult:
        inverted = self._invert(should_trigger)
        advanced = diff.get("head_advanced", False)
        new_commits = diff.get("new_commits", []) or []
        new_commit_shas = diff.get("new_commit_shas", []) or []
        post_head = self.post_state.head_sha if self.post_state else ""

        if inverted:
            if new_commit_shas or new_commits:
                return AssertionResult(
                    text=assertion,
                    passed=False,
                    evidence="Skill should not have triggered, but new commit(s) were created",
                )
            return AssertionResult(
                text=assertion,
                passed=True,
                evidence="No new commit was created (skill did not trigger)",
            )

        if not new_commit_shas and not new_commits:
            return AssertionResult(
                text=assertion,
                passed=False,
                evidence=(
                    "HEAD may have moved, but no new commit was created in this run. "
                    f"head_advanced={advanced}, new_commits={new_commits}"
                ),
            )
        if new_commit_shas and post_head and post_head not in new_commit_shas:
            return AssertionResult(
                text=assertion,
                passed=False,
                evidence=(
                    f"New commit(s) appeared ({len(new_commit_shas)}), but current HEAD "
                    f"({post_head[:12]}) is not one of them. The new commit is not on the "
                    f"current branch."
                ),
            )
        return AssertionResult(
            text=assertion,
            passed=True,
            evidence=f"New commit on current branch (HEAD {post_head[:12] if post_head else '?'})",
        )

    def _check_pushed(self, assertion: str, diff: dict, agent_output: str, should_trigger: bool) -> AssertionResult:
        inverted = self._invert(should_trigger)
        new_remote_branches = diff.get("new_remote_branches", []) or []
        eval_branch = diff.get("eval_branch")
        eval_branch_pushed = diff.get("eval_branch_pushed", False)
        eval_branch_pushed_matches_head = diff.get("eval_branch_pushed_matches_head", False)
        post_head = self.post_state.head_sha if self.post_state else ""

        if inverted:
            if new_remote_branches:
                return AssertionResult(
                    text=assertion,
                    passed=False,
                    evidence=(
                        f"Skill should not have triggered, but new remote branches appeared: {new_remote_branches}"
                    ),
                )
            if eval_branch_pushed:
                return AssertionResult(
                    text=assertion,
                    passed=False,
                    evidence="Skill should not have triggered, but eval branch was pushed",
                )
            return AssertionResult(
                text=assertion,
                passed=True,
                evidence="No new remote branches (skill did not trigger)",
            )

        if not eval_branch:
            return AssertionResult(
                text=assertion,
                passed=False,
                evidence=("No eval-created branch in this run; cannot verify that the right branch was pushed."),
            )
        if not eval_branch_pushed:
            return AssertionResult(
                text=assertion,
                passed=False,
                evidence=(f"Eval branch {eval_branch!r} was not pushed. new_remote_branches={new_remote_branches}"),
            )
        if not eval_branch_pushed_matches_head:
            return AssertionResult(
                text=assertion,
                passed=False,
                evidence=(
                    f"Eval branch {eval_branch!r} was pushed, but its remote HEAD does not "
                    f"match the local HEAD ({post_head[:12] if post_head else '?'})."
                ),
            )
        return AssertionResult(
            text=assertion,
            passed=True,
            evidence=(f"Eval branch {eval_branch!r} pushed with HEAD {post_head[:12] if post_head else '?'}"),
        )

    def _check_pr_created(
        self,
        assertion: str,
        diff: dict,
        agent_output: str,
        should_trigger: bool,
        output_dir: Path | None = None,
    ) -> AssertionResult:
        inverted = self._invert(should_trigger)
        new_prs = diff.get("new_open_prs", []) or []
        eval_branch = diff.get("eval_branch")

        source_repo = self._source_repo_from_meta(output_dir)
        live_pr: Optional[dict] = None
        # Snapshot mode grades from recorded state only; live gh
        # corroboration is disabled (the remote may have changed since).
        if source_repo and eval_branch and self.snapshot is None:
            live_pr = _get_fetch_pr_fn()(eval_branch, source_repo)

        if inverted:
            if new_prs:
                return AssertionResult(
                    text=assertion,
                    passed=False,
                    evidence=(
                        f"Skill should not have triggered, but new PR(s) appeared: {[p.get('number') for p in new_prs]}"
                    ),
                )
            if live_pr and _is_open_pr_state(live_pr.get("state")):
                return AssertionResult(
                    text=assertion,
                    passed=False,
                    evidence=(
                        f"Skill should not have triggered, but gh pr view reports an "
                        f"open PR for {eval_branch!r} (#{live_pr.get('number')})"
                    ),
                )
            return AssertionResult(
                text=assertion,
                passed=True,
                evidence="No new PRs were opened (skill did not trigger)",
            )

        if not new_prs:
            if live_pr and _is_open_pr_state(live_pr.get("state")):
                return AssertionResult(
                    text=assertion,
                    passed=True,
                    evidence=(
                        f"State snapshot shows no new PRs, but gh pr view confirms an "
                        f"open PR #{live_pr.get('number')} for eval branch {eval_branch!r}"
                    ),
                )
            return AssertionResult(
                text=assertion,
                passed=False,
                evidence="No new PRs appeared in this run (state diff shows no new PRs)",
            )
        if not eval_branch:
            return AssertionResult(
                text=assertion,
                passed=False,
                evidence=(
                    f"New PR(s) {[p.get('number') for p in new_prs]} appeared, but no "
                    f"eval-created branch was identified in this run; cannot verify the "
                    f"PR is for the eval branch."
                ),
            )
        matching = [p for p in new_prs if p.get("headRefName") == eval_branch and _is_open_pr_state(p.get("state"))]
        if not matching:
            return AssertionResult(
                text=assertion,
                passed=False,
                evidence=(
                    f"New PR(s) {[p.get('number') for p in new_prs]} appeared, but none "
                    f"have headRefName matching eval branch {eval_branch!r} with state OPEN. "
                    f"head refs: {[p.get('headRefName') for p in new_prs]}, "
                    f"states: {[p.get('state') for p in new_prs]}"
                ),
            )

        if live_pr is not None and not _is_open_pr_state(live_pr.get("state")):
            return AssertionResult(
                text=assertion,
                passed=False,
                evidence=(
                    f"State snapshot shows open PR(s) {[p.get('number') for p in matching]} "
                    f"for eval branch {eval_branch!r}, but gh pr view reports the PR is "
                    f"{live_pr.get('state')!r}; the PR was likely closed/merged between "
                    f"snapshot and grading."
                ),
            )

        numbers = [p.get("number") for p in matching]
        evidence = f"PR(s) for eval branch {eval_branch!r}: {numbers}"
        if live_pr is not None:
            evidence += f" (corroborated by gh pr view: state={live_pr.get('state')!r})"
        return AssertionResult(
            text=assertion,
            passed=True,
            evidence=evidence,
        )
