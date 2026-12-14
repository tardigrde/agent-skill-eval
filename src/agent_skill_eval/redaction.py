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

import os
import re
from pathlib import Path

REDACTED = "***REDACTED***"
MIN_SECRET_LENGTH = 12

_SENSITIVE_NAME_RE = re.compile(r"(_API_KEY|_TOKEN|SECRET|PASSWORD|RESPONSES_API_|AGENTIC_CHAT_)", re.IGNORECASE)


def credential_values(extra_key_files: tuple[Path | str, ...] = (), min_length: int = MIN_SECRET_LENGTH) -> list[str]:
    """Exact credential values worth scrubbing: env values + key-file contents."""
    values: set[str] = set()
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
            from agent_skill_eval.atomic import write_text_atomic

            write_text_atomic(path, redacted)
        except OSError:
            return 0
    return count
