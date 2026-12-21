"""Subprocess execution helper with mandatory default timeouts."""

from __future__ import annotations

import os
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final

from agent_skill_eval.infra.logging import get_logger

DEFAULT_LOCAL_CMD_TIMEOUT: Final[float] = 60.0
DEFAULT_GIT_NETWORK_TIMEOUT: Final[float] = 180.0
DEFAULT_HARBOR_JOB_TIMEOUT: Final[float] = 3600.0

_logger = get_logger("infra.subprocess")


def run_cmd(
    args: Sequence[str],
    *,
    cwd: Path | str | None = None,
    env: Mapping[str, str] | None = None,
    timeout: float = DEFAULT_LOCAL_CMD_TIMEOUT,
    capture_output: bool = True,
    text: bool = True,
    check: bool = False,
    stdin_input: str | bytes | None = None,
) -> subprocess.CompletedProcess[str] | subprocess.CompletedProcess[bytes]:
    """Run a subprocess with a mandatory positive timeout.

    Centralizes command execution so host-side git, CLI, and Harbor calls
    cannot hang indefinitely when a child process stalls.
    """
    if timeout <= 0:
        raise ValueError(f"timeout must be positive, got {timeout!r}")

    cmd = [str(part) for part in args]
    run_env = dict(env) if env is not None else None
    cwd_path = os.fspath(cwd) if cwd is not None else None

    _logger.debug("Running subprocess (timeout=%.1fs, cwd=%s): %s", timeout, cwd_path or ".", cmd[0] if cmd else "")
    return subprocess.run(
        cmd,
        cwd=cwd_path,
        env=run_env,
        timeout=timeout,
        capture_output=capture_output,
        text=text,
        check=check,
        input=stdin_input,
    )
