"""Targeted regrade snapshots (plan.md Phase 2, issue #30 narrowed).

At the post-grade, pre-cleanup point the runner records:

- a full pre/post workspace *listing* (path, size, sha256, mode — hashes
  only, .git excluded) so snapshot-mode ``file_unchanged`` and dirty
  premises compare recorded data instead of live git;
- *contents* only for files grading actually reads: structured-assertion
  paths, files changed during the run (from the recorded post state),
  and the judge-visible files — under named caps, with every skip
  recorded by reason. Symlinks are never followed for content.

Stored contents pass through exact-value redaction; the stored sha256 in
the manifest is of the redacted copy that is actually on disk.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from pathlib import Path
from typing import Optional

from agent_skill_eval.atomic import write_bytes_atomic, write_text_atomic
from agent_skill_eval.redaction import credential_values, redact_text

SNAPSHOT_PER_FILE_MAX_BYTES = 256 * 1024
SNAPSHOT_PER_RUN_MAX_BYTES = 2 * 1024 * 1024
LISTING_HASH_MAX_BYTES = 4 * 1024 * 1024
LISTING_MAX_ENTRIES = 10_000
SNAPSHOT_DIRNAME = "snapshot"
MANIFEST_FILENAME = "manifest.json"
LISTING_FILENAME = "listing.json"

# Same exclusions the LLM judge applies (graders._EXCLUDED_DIRS): VCS and
# per-agent skill-install trees are not agent artifacts.
_JUDGE_EXCLUDED_DIRS = (".git", ".claude", ".opencode", ".codex", ".agents", ".fake")
_SECRET_BASENAMES = {"id_rsa", "id_ed25519", "id_dsa", "id_ecdsa"}
_SECRET_DIR_PARTS = {"secrets", "credentials", ".kube", ".aws", ".gnupg", ".ssh"}
_SECRET_STEM_TOKENS = {"secret", "secrets", "credential", "credentials", "passwd", "password", "token", "tokens"}
LISTING_TOTAL_HASH_MAX_BYTES = 64 * 1024 * 1024


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def list_workspace(workspace: Path) -> tuple[list[dict], bool]:
    """Hash listing of a workspace (``.git`` excluded, symlinks not followed).

    Returns (entries, truncated). Entries are sorted by path and include
    directories and symlinks (never followed); files over the per-file
    hash cap, or beyond the total hash budget, keep size/mode with
    sha256=None so a huge cloned tree cannot make capture unbounded.
    """
    entries: list[dict] = []
    truncated = False
    hashed_bytes = 0

    class _Truncated(Exception):
        pass

    def add(entry: dict) -> None:
        entries.append(entry)
        if len(entries) >= LISTING_MAX_ENTRIES:
            raise _Truncated

    def link_target(path: Path) -> str | None:
        try:
            return os.readlink(path)
        except OSError:
            return None

    try:
        for dirpath, dirnames, filenames in os.walk(workspace):
            dirnames[:] = sorted(d for d in dirnames if d != ".git")
            for name in dirnames:
                path = Path(dirpath) / name
                try:
                    rel = path.relative_to(workspace).as_posix()
                    info = path.lstat()
                except (ValueError, OSError):
                    continue
                mode = stat.S_IMODE(info.st_mode)
                if path.is_symlink():
                    add(
                        {
                            "path": rel,
                            "type": "symlink",
                            "size": info.st_size,
                            "sha256": None,
                            "mode": mode,
                            "target": link_target(path),
                        }
                    )
                else:
                    add({"path": rel, "type": "dir", "size": info.st_size, "sha256": None, "mode": mode})
            for name in sorted(filenames):
                path = Path(dirpath) / name
                try:
                    rel = path.relative_to(workspace).as_posix()
                except ValueError:
                    continue
                try:
                    info = path.lstat()
                except OSError:
                    continue
                mode = stat.S_IMODE(info.st_mode)
                if path.is_symlink():
                    add(
                        {
                            "path": rel,
                            "type": "symlink",
                            "size": info.st_size,
                            "sha256": None,
                            "mode": mode,
                            "target": link_target(path),
                        }
                    )
                elif stat.S_ISREG(info.st_mode):
                    digest = None
                    if (
                        info.st_size <= LISTING_HASH_MAX_BYTES
                        and hashed_bytes + info.st_size <= LISTING_TOTAL_HASH_MAX_BYTES
                    ):
                        try:
                            data = path.read_bytes()
                        except OSError:
                            data = None
                        if data is not None and len(data) <= LISTING_HASH_MAX_BYTES:
                            digest = _sha256_bytes(data)
                            hashed_bytes += len(data)
                    add({"path": rel, "type": "file", "size": info.st_size, "sha256": digest, "mode": mode})
                else:
                    add({"path": rel, "type": "other", "size": info.st_size, "sha256": None, "mode": mode})
    except _Truncated:
        truncated = True
    entries.sort(key=lambda e: e["path"])
    return entries, truncated


def _is_secret_path(rel_posix: str) -> bool:
    parts = Path(rel_posix).parts
    lowered_parts = [p.lower() for p in parts]
    if any(part in _SECRET_DIR_PARTS for part in lowered_parts):
        return True
    name = lowered_parts[-1] if parts else ""
    if name.startswith(".env"):
        # .env.example/.sample/.template are documentation, not credentials.
        return not any(marker in name for marker in (".example", ".sample", ".template"))
    if name in _SECRET_BASENAMES or name in {".npmrc", ".netrc", ".dockercfg", ".git-credentials"}:
        return True
    if name.endswith((".key", ".pem", ".p12", ".pfx")):
        return True
    stem = name.rsplit(".", 1)[0]
    tokens = [t for t in re.split(r"[^a-z0-9]+", stem) if t]
    if any(token in _SECRET_STEM_TOKENS for token in tokens):
        return True
    return "apikey" in "".join(tokens) or "api-key" in name or "api_key" in name


def _judge_visible_files(workspace: Path, limit: int = 10) -> list[str]:
    root = workspace.resolve(strict=False)
    found: list[str] = []
    for dirpath, dirnames, filenames in os.walk(workspace):
        dirnames[:] = [d for d in dirnames if d not in _JUDGE_EXCLUDED_DIRS]
        for filename in sorted(filenames):
            path = Path(dirpath) / filename
            if path.is_symlink():
                continue
            try:
                if not path.resolve(strict=False).is_relative_to(root):
                    continue
                found.append(path.relative_to(workspace).as_posix())
            except (OSError, ValueError):
                continue
    return sorted(found)[:limit]


def fixture_hashes(fixture_files: dict[str, Path]) -> dict[str, str]:
    """Content hashes of fixture sources, keyed by workspace-relative target."""
    out: dict[str, str] = {}
    for rel, source in fixture_files.items():
        try:
            if source.is_dir():
                for item in sorted(source.rglob("*")):
                    if item.is_file() and not item.is_symlink():
                        sub = item.relative_to(source).as_posix()
                        out[f"{rel}/{sub}"] = _sha256_bytes(item.read_bytes())
            elif source.is_file():
                out[rel] = _sha256_bytes(source.read_bytes())
        except OSError:
            continue
    return out


def capture_snapshot(
    *,
    workspace: Path,
    config_dir: Path,
    eval_id: str,
    agent: str,
    with_skill: bool,
    run_index: int,
    skill_name: str,
    skill_hash: Optional[str],
    eval_case_hash: str,
    fixture_hash_map: dict[str, str],
    structured_paths: list[str],
    changed_files: list[str],
    pre_listing: list[dict],
    pre_truncated: bool,
    grader_key_file: Optional[Path] = None,
    values: Optional[list[str]] = None,
) -> dict:
    """Capture listing + targeted contents under ``config_dir/snapshot/``."""
    snapshot_dir = config_dir / SNAPSHOT_DIRNAME
    files_dir = snapshot_dir / "files"
    files_dir.mkdir(parents=True, exist_ok=True)

    post_listing, post_truncated = list_workspace(workspace)
    write_text_atomic(
        snapshot_dir / LISTING_FILENAME,
        json.dumps(
            {
                "pre": pre_listing,
                "post": post_listing,
                "pre_truncated": pre_truncated,
                "post_truncated": post_truncated,
            },
            indent=2,
        ),
    )

    # Priority order under the per-run cap: structured-assertion paths
    # first, then changed files, then judge-visible fillers. Alphabetical
    # capture would let judge files starve the paths grading needs.
    ordered: list[str] = []

    def _add_wanted(rel: str) -> None:
        if rel and rel not in ordered:
            ordered.append(rel)

    for rel in sorted(structured_paths):
        if rel:
            _add_wanted(rel.replace("\\", "/"))
    for rel in sorted(changed_files):
        # git porcelain renames arrive as "old -> new".
        _add_wanted(rel.rsplit(" -> ", 1)[-1].strip().strip('"'))
    for rel in _judge_visible_files(workspace):
        _add_wanted(rel)

    if values is None:
        key_files = (grader_key_file,) if grader_key_file else ()
        values = credential_values(key_files)

    root = workspace.resolve(strict=False)
    captured: list[dict] = []
    skipped: list[dict] = []
    redactions = 0
    stored_bytes = 0

    for rel in ordered:
        dest = workspace / rel
        if ".." in Path(rel).parts or Path(rel).is_absolute():
            skipped.append({"path": rel, "reason": "outside_workspace"})
            continue
        if not dest.resolve(strict=False).is_relative_to(root):
            skipped.append({"path": rel, "reason": "outside_workspace"})
            continue
        if _is_secret_path(rel):
            skipped.append({"path": rel, "reason": "secret_excluded"})
            continue
        if dest.is_symlink():
            skipped.append({"path": rel, "reason": "symlink"})
            continue
        if not dest.exists():
            skipped.append({"path": rel, "reason": "missing"})
            continue
        if not dest.is_file():
            skipped.append({"path": rel, "reason": "binary"})
            continue
        try:
            size = dest.stat().st_size
        except OSError:
            skipped.append({"path": rel, "reason": "missing"})
            continue
        if size > SNAPSHOT_PER_FILE_MAX_BYTES:
            skipped.append({"path": rel, "reason": "too_large"})
            continue
        if stored_bytes + size > SNAPSHOT_PER_RUN_MAX_BYTES:
            skipped.append({"path": rel, "reason": "capped"})
            continue
        try:
            raw = dest.read_bytes()
        except OSError:
            skipped.append({"path": rel, "reason": "missing"})
            continue
        # Post-read guard: the file may have grown since stat().
        if len(raw) > SNAPSHOT_PER_FILE_MAX_BYTES:
            skipped.append({"path": rel, "reason": "too_large"})
            continue
        if b"\0" in raw[:8192]:
            skipped.append({"path": rel, "reason": "binary"})
            continue
        text = raw.decode("utf-8", errors="replace")
        text, count = redact_text(text, values)
        stored = text.encode("utf-8")
        if stored_bytes + len(stored) > SNAPSHOT_PER_RUN_MAX_BYTES:
            skipped.append({"path": rel, "reason": "capped"})
            continue
        redactions += count
        target = files_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        write_bytes_atomic(target, stored)
        stored_bytes += len(stored)
        captured.append(
            {
                "path": rel,
                "sha256": _sha256_bytes(stored),
                "size": len(stored),
                "redacted": count > 0,
            }
        )

    captured.sort(key=lambda f: f["path"])
    skipped.sort(key=lambda s: s["path"])
    manifest = {
        "schema_version": 1,
        "kind": "regrade-snapshot",
        "eval_id": eval_id,
        "agent": agent,
        "with_skill": with_skill,
        "run_index": run_index,
        "skill_name": skill_name,
        "skill_hash": skill_hash,
        "eval_case_hash": eval_case_hash,
        "fixture_hashes": fixture_hash_map,
        "files": captured,
        "skipped": skipped,
        "redactions": redactions,
        "listing": {
            "pre_entries": len(pre_listing),
            "post_entries": len(post_listing),
            "pre_truncated": pre_truncated,
            "post_truncated": post_truncated,
        },
    }
    write_text_atomic(snapshot_dir / MANIFEST_FILENAME, json.dumps(manifest, indent=2))
    return manifest


def load_snapshot(config_dir: Path) -> Optional[dict]:
    """Load a snapshot manifest + listing for one config dir, or None."""
    snapshot_dir = config_dir / SNAPSHOT_DIRNAME
    manifest_path = snapshot_dir / MANIFEST_FILENAME
    if not manifest_path.is_file():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(manifest, dict):
        return None
    # A missing/corrupt listing must read as truncated (evidence
    # unavailable -> skipped), never as an empty decisive listing.
    listing = {"pre": [], "post": [], "pre_truncated": True, "post_truncated": True}
    listing_path = snapshot_dir / LISTING_FILENAME
    if listing_path.is_file():
        try:
            loaded = json.loads(listing_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                listing = loaded
        except (OSError, json.JSONDecodeError):
            pass
    return {"manifest": manifest, "listing": listing, "dir": snapshot_dir}
