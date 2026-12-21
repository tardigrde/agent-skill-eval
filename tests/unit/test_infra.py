"""Guardrail tests for M0: infra helpers, timeouts, lazy dotenv, and LLMGrader client safety."""

from __future__ import annotations

import ast
import logging
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from agent_skill_eval.cli import app
from agent_skill_eval.graders import DEFAULT_GRADER_MAX_RETRIES, DEFAULT_GRADER_TIMEOUT, LLMGrader
from agent_skill_eval.infra.logging import ROOT_LOGGER_NAME, configure_logging, get_logger, resolve_log_level
from agent_skill_eval.infra.signals import CancellationState, install_signal_handlers
from agent_skill_eval.infra.subprocess import run_cmd

SRC_ROOT = Path(__file__).resolve().parents[2] / "src" / "agent_skill_eval"


class TestLoggingInfra:
    def test_resolve_log_level_flags_and_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("ASE_LOG_LEVEL", raising=False)
        assert resolve_log_level() == logging.WARNING
        assert resolve_log_level(verbose=True) == logging.DEBUG
        assert resolve_log_level(quiet=True) == logging.ERROR
        assert resolve_log_level(verbose=True, quiet=True) == logging.WARNING

        monkeypatch.setenv("ASE_LOG_LEVEL", "info")
        assert resolve_log_level() == logging.INFO

    def test_configure_logging_is_idempotent(self) -> None:
        logger = configure_logging(verbose=True)
        configure_logging(quiet=True)
        assert logger.name == ROOT_LOGGER_NAME
        assert len(logger.handlers) == 1
        assert logger.level == logging.ERROR

    def test_get_logger_namespaces_children(self) -> None:
        assert get_logger().name == ROOT_LOGGER_NAME
        assert get_logger("runner").name == f"{ROOT_LOGGER_NAME}.runner"
        assert get_logger(f"{ROOT_LOGGER_NAME}.harbor").name == f"{ROOT_LOGGER_NAME}.harbor"


class TestSubprocessInfra:
    def test_run_cmd_rejects_non_positive_timeout(self) -> None:
        with pytest.raises(ValueError, match="timeout must be positive"):
            run_cmd([sys.executable, "-c", "pass"], timeout=0)

    def test_run_cmd_enforces_timeout(self) -> None:
        with pytest.raises(subprocess.TimeoutExpired):
            run_cmd([sys.executable, "-c", "import time; time.sleep(5)"], timeout=0.1)

    def test_ast_no_untimed_subprocess_run_in_src(self) -> None:
        """Every subprocess.run() call under src/ must declare an explicit timeout."""
        offenders: list[str] = []
        for path in sorted(SRC_ROOT.rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                func = node.func
                is_subprocess_run = (
                    isinstance(func, ast.Attribute)
                    and func.attr == "run"
                    and isinstance(func.value, ast.Name)
                    and func.value.id == "subprocess"
                )
                if not is_subprocess_run:
                    continue
                has_timeout = any(kw.arg == "timeout" for kw in node.keywords)
                if not has_timeout:
                    rel = path.relative_to(SRC_ROOT)
                    offenders.append(f"{rel}:{node.lineno}")
        assert offenders == [], f"Untimed subprocess.run calls found: {offenders}"


class TestSignalsInfra:
    def test_cancellation_runs_lifo_once_and_swallows_callback_errors(self) -> None:
        state = CancellationState()
        order: list[str] = []

        def broken() -> None:
            order.append("broken")
            raise RuntimeError("boom")

        state.register_cleanup(lambda: order.append("first"))
        state.register_cleanup(broken)
        state.register_cleanup(lambda: order.append("last"))

        assert not state.cancelled
        state.cancel("SIGINT")
        state.cancel("SIGTERM")  # idempotent second cancel

        assert state.cancelled
        assert state.signal_name == "SIGINT"
        assert order == ["last", "broken", "first"]

    def test_install_signal_handlers_safe_in_worker_thread(self) -> None:
        seen: list[bool] = []

        def worker() -> None:
            with install_signal_handlers() as state:
                seen.append(state.cancelled)

        t = threading.Thread(target=worker)
        t.start()
        t.join(timeout=5)
        assert seen == [False]


class TestCliImportAndFlags:
    def test_importing_cli_does_not_load_dotenv(self, tmp_path: Path) -> None:
        (tmp_path / ".env").write_text("ASE_M0_DOTENV_SENTINEL=loaded_at_import\n", encoding="utf-8")
        env = {k: v for k, v in os.environ.items() if k != "ASE_M0_DOTENV_SENTINEL"}
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import os, agent_skill_eval.cli; print(os.environ.get('ASE_M0_DOTENV_SENTINEL', 'NOT_LOADED'))",
            ],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        assert proc.stdout.strip() == "NOT_LOADED"

    def test_version_short_flag_preserved(self) -> None:
        runner = CliRunner()
        res = runner.invoke(app, ["-v"])
        assert res.exit_code == 0
        assert "agent-skill-eval" in res.output


class TestLLMGraderClientHardening:
    def test_timeout_defaults_and_env_override(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("ASE_GRADER_TIMEOUT", raising=False)
        grader = LLMGrader(model="gpt-4o-mini")
        assert grader.timeout == DEFAULT_GRADER_TIMEOUT
        assert grader.max_retries == DEFAULT_GRADER_MAX_RETRIES

        monkeypatch.setenv("ASE_GRADER_TIMEOUT", "15.5")
        grader_env = LLMGrader(model="gpt-4o-mini")
        assert grader_env.timeout == 15.5

        with pytest.raises(ValueError, match="positive"):
            LLMGrader(model="gpt-4o-mini", timeout=0)

    def test_client_init_is_thread_safe_and_passes_timeout(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test-m0")
        created: list[dict[str, object]] = []

        def fake_openai(**kwargs: object) -> object:
            time.sleep(0.05)
            created.append(kwargs)
            return object()

        grader = LLMGrader(
            model="gpt-4o-mini",
            base_url="https://api.openai.com/v1",
            timeout=12.5,
            max_retries=1,
        )
        results: list[object] = []
        barrier = threading.Barrier(6)

        def worker() -> None:
            barrier.wait()
            results.append(grader.client)

        with patch("agent_skill_eval.graders.OpenAI", side_effect=fake_openai):
            threads = [threading.Thread(target=worker) for _ in range(6)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=5)

        assert len(created) == 1
        assert created[0]["timeout"] == 12.5
        assert created[0]["max_retries"] == 1
        assert len({id(r) for r in results}) == 1
