"""Atomic artifact writes (plan.md Phase 4, item 24).

Every per-run and iteration artifact is written to a hidden temp file in
the destination directory and moved into place with ``os.replace``, so a
killed process never leaves a truncated JSON file where readers expect a
complete one, and a reader never sees a half-written artifact. Temp names
start with ``.tmp-`` so leaf-directory scans (which glob ``eval-*`` /
``iteration-*``) never mistake them for run artifacts. Files are fsynced
before the rename (best-effort directory fsync after); an existing
destination's mode is preserved across the replace.
"""

from __future__ import annotations

import json
import os
import stat
import uuid
from pathlib import Path


def _tmp_path(dest: Path) -> Path:
    return dest.parent / f".tmp-{dest.name[:40]}-{os.getpid()}-{uuid.uuid4().hex[:8]}"


def _replace_atomic(dest: Path, write) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path(dest)
    try:
        with open(tmp, "wb") as fh:
            write(fh)
            fh.flush()
            os.fsync(fh.fileno())
        if dest.exists():
            try:
                os.chmod(tmp, stat.S_IMODE(dest.stat().st_mode))
            except OSError:
                pass
        os.replace(tmp, dest)
        try:
            dir_fd = os.open(dest.parent, os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            pass
    finally:
        if tmp.exists():
            tmp.unlink()


def write_text_atomic(dest: Path, text: str) -> None:
    _replace_atomic(dest, lambda fh: fh.write(text.encode("utf-8")))


def write_bytes_atomic(dest: Path, data: bytes) -> None:
    _replace_atomic(dest, lambda fh: fh.write(data))


def write_json_atomic(dest: Path, data) -> None:
    write_text_atomic(dest, json.dumps(data, indent=2))
