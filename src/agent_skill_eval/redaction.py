"""Exact-value secret redaction for persisted artifacts (Phase 2).

Redaction runs *after* grading, never inside the harness while a run is
live: in-memory grading sees the real output, and only the copies written
to disk (logs, output.txt, snapshot contents, trajectories) are scrubbed.
Only exact credential values of a minimum length are replaced — substring
scrubbing of short/common values would corrupt evidence the deterministic
grader re-reads on regrade. This is mitigation, not a guarantee: encoded
or split copies of a secret are not caught, and raw logs remain sensitive
local artifacts.
"""

from __future__ import annotations

import logging
import os
import re
import threading
from pathlib import Path

from agent_skill_eval.atomic import write_text_atomic

logger = logging.getLogger(__name__)

REDACTED = "***REDACTED***"
MIN_SECRET_LENGTH = 12

_SENSITIVE_NAME_RE = re.compile(r"(_API_KEY|_TOKEN|SECRET|PASSWORD|RESPONSES_API_|AGENTIC_CHAT_)", re.IGNORECASE)
_RUNTIME_SECRETS_LOCK = threading.Lock()
_RUNTIME_SECRETS: set[str] = set()


def register_runtime_secret(value: str | None, *, min_length: int = MIN_SECRET_LENGTH) -> None:
    """Register an in-memory secret (e.g. discovered OpenCode API key) for redaction."""
    if not value:
        return
    candidate = value.strip()
    if len(candidate) >= min_length:
        with _RUNTIME_SECRETS_LOCK:
            _RUNTIME_SECRETS.add(candidate)


def clear_runtime_secrets() -> None:
    """Clear registered runtime secrets (primarily for test isolation)."""
    with _RUNTIME_SECRETS_LOCK:
        _RUNTIME_SECRETS.clear()


def credential_values(extra_key_files: tuple[Path | str, ...] = (), min_length: int = MIN_SECRET_LENGTH) -> list[str]:
    """Exact credential values worth scrubbing: env values + runtime secrets + key-file contents."""
    values: set[str] = set()
    with _RUNTIME_SECRETS_LOCK:
        for secret in _RUNTIME_SECRETS:
            if len(secret) >= min_length:
                values.add(secret)
    for name, value in os.environ.items():
        if _SENSITIVE_NAME_RE.search(name):
            candidate = value.strip()
            if len(candidate) >= min_length:
                values.add(candidate)
    for key_file in extra_key_files:
        if not key_file:
            continue
        try:
            candidate = Path(key_file).read_text(encoding="utf-8", errors="ignore").strip()
        except OSError:
            continue
        if len(candidate) >= min_length:
            values.add(candidate)
    # Longest first so overlapping values redact cleanly.
    return sorted(values, key=len, reverse=True)


def redact_text(text: str, values: list[str]) -> tuple[str, int]:
    """Replace exact occurrences of each value; returns (text, replacements)."""
    count = 0
    for value in values:
        occurrences = text.count(value)
        if occurrences:
            text = text.replace(value, REDACTED)
            count += occurrences
    return text, count


def redact_obj(obj: object, values: list[str]) -> tuple[object, int]:
    """Recursively redact secret strings inside a JSON-compatible object in memory."""
    if not values:
        return obj, 0
    if isinstance(obj, str):
        return redact_text(obj, values)
    if isinstance(obj, list):
        total = 0
        out_list = []
        for item in obj:
            redacted_item, c = redact_obj(item, values)
            out_list.append(redacted_item)
            total += c
        return out_list, total
    if isinstance(obj, dict):
        total = 0
        out_dict = {}
        for k, v in obj.items():
            redacted_k = k
            if isinstance(k, str):
                redacted_k, kc = redact_text(k, values)
                total += kc
            redacted_v, vc = redact_obj(v, values)
            out_dict[redacted_k] = redacted_v
            total += vc
        return out_dict, total
    return obj, 0


def redact_file(path: Path, values: list[str]) -> int:
    """Redact one persisted text file in place; returns replacement count."""
    if not values or not path.is_file():
        return 0
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return 0
    redacted, count = redact_text(text, values)
    if count:
        try:
            write_text_atomic(path, redacted)
        except OSError:
            return 0
    return count


def redact_tree(root: Path, values: list[str]) -> int:
    """Mask secrets in every file below root, binaries included; returns files changed.

    The mask has the same byte length as the secret, so binary formats such as
    the agent's SQLite session database keep their layout. Symlinks are skipped.
    """
    needles = [value.encode("utf-8") for value in values if value]
    if not needles or not root.is_dir():
        return 0
    changed = 0
    for path in root.rglob("*"):
        if path.is_symlink() or not path.is_file():
            continue
        try:
            data = path.read_bytes()
            masked = data
            for needle in needles:
                masked = masked.replace(needle, b"*" * len(needle))
            if masked != data:
                path.write_bytes(masked)
                changed += 1
        except OSError as exc:
            logger.warning("Could not redact %s: %s", path, exc)
    return changed
