"""Graceful SIGINT/SIGTERM cancellation state and cleanup registry."""

from __future__ import annotations

import signal
import threading
from collections.abc import Callable
from contextlib import contextmanager
from types import FrameType
from typing import Iterator

from agent_skill_eval.infra.logging import get_logger

_logger = get_logger("infra.signals")


class CancellationState:
    """Thread-safe cancellation flag with ordered LIFO cleanup callbacks."""

    def __init__(self) -> None:
        self._event = threading.Event()
        self._lock = threading.Lock()
        self._signal_name: str | None = None
        self._callbacks: list[Callable[[], None]] = []

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    @property
    def signal_name(self) -> str | None:
        with self._lock:
            return self._signal_name

    def register_cleanup(self, callback: Callable[[], None]) -> None:
        """Register a cleanup callback invoked on cancellation or finalize."""
        with self._lock:
            self._callbacks.append(callback)

    def cancel(self, signal_name: str = "CANCEL") -> None:
        """Mark state cancelled and run registered cleanup callbacks once."""
        with self._lock:
            already_cancelled = self._event.is_set()
            if not already_cancelled:
                self._signal_name = signal_name
                self._event.set()
            callbacks = list(reversed(self._callbacks))
            self._callbacks.clear()
        if not already_cancelled:
            _logger.warning("Cancellation requested (%s); running %d cleanup hook(s).", signal_name, len(callbacks))
            for cb in callbacks:
                try:
                    cb()
                except Exception:
                    _logger.debug("Cleanup callback failed during cancellation.", exc_info=True)

    def reset(self) -> None:
        """Clear cancellation state and callbacks (primarily for tests)."""
        with self._lock:
            self._event.clear()
            self._signal_name = None
            self._callbacks.clear()


@contextmanager
def install_signal_handlers(state: CancellationState | None = None) -> Iterator[CancellationState]:
    """Install SIGINT/SIGTERM handlers that trigger ``CancellationState``.

    Only installs OS signal handlers when invoked from the main thread;
    from worker threads, yields the state without mutating process signals.
    """
    active = state or CancellationState()
    if threading.current_thread() is not threading.main_thread():
        yield active
        return

    previous: dict[signal.Signals, object] = {}

    def _handler(signum: int, _frame: FrameType | None) -> None:
        try:
            sig_name = signal.Signals(signum).name
        except ValueError:
            sig_name = f"SIG({signum})"
        first = not active.cancelled
        active.cancel(sig_name)
        if not first:
            # Second interrupt forces immediate KeyboardInterrupt.
            raise KeyboardInterrupt(f"Forced exit on repeated {sig_name}")

    for sig in (signal.SIGINT, signal.SIGTERM):
        previous[sig] = signal.getsignal(sig)
        signal.signal(sig, _handler)

    try:
        yield active
    finally:
        for sig, prev in previous.items():
            signal.signal(sig, prev)  # type: ignore[arg-type]
