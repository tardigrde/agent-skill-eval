"""Execution backends for running skill evaluation suites."""

from __future__ import annotations

from agent_skill_eval.backends.harbor.backend import HarborBackend
from agent_skill_eval.backends.native.backend import NativeBackend
from agent_skill_eval.backends.protocol import (
    BackendCapabilities,
    ExecutionBackend,
    RunRequest,
    RunResult,
)

BACKENDS: dict[str, type[ExecutionBackend]] = {
    "native": NativeBackend,
    "harbor": HarborBackend,
}


def get_backend(name: str) -> ExecutionBackend:
    """Instantiate a registered execution backend by name ('harbor' or 'native')."""
    normalized = name.strip().lower()
    cls = BACKENDS.get(normalized)
    if cls is None:
        supported = ", ".join(sorted(BACKENDS))
        raise ValueError(f"Unknown backend {name!r}; expected one of: {supported}")
    return cls()


__all__ = [
    "BACKENDS",
    "BackendCapabilities",
    "ExecutionBackend",
    "HarborBackend",
    "NativeBackend",
    "RunRequest",
    "RunResult",
    "get_backend",
]
