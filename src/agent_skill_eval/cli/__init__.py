"""CLI package: registers all Typer subcommands and re-exports compatibility symbols."""

from __future__ import annotations

# Import command modules to register Typer commands on `app`.
from agent_skill_eval.cli import grade_cmd as _grade_cmd
from agent_skill_eval.cli import ops_cmd as _ops_cmd
from agent_skill_eval.cli import report_cmd as _report_cmd
from agent_skill_eval.cli import run_cmd as _run_cmd
from agent_skill_eval.cli import suite_cmd as _suite_cmd
from agent_skill_eval.cli.app import app, console, main
from agent_skill_eval.cli.common import (
    AGENT_CHOICES,
    CODEX_SANDBOXES,
    _append_manifest_rerun_context,
    _cleanup_iteration,
    _cleanup_manifest,
    _failed_rerun_commands,
    _grader_candidate_overlap,
    _grader_settings,
    _parse_agent_models,
    _parse_agent_type_options,
    _resolve_cli_profile,
    _validate_codex_sandbox,
)
from agent_skill_eval.cli.grade_cmd import grade
from agent_skill_eval.cli.ops_cmd import cleanup, doctor
from agent_skill_eval.cli.report_cmd import archive_run, compare, diagnose, portfolio, report, report_all, status
from agent_skill_eval.cli.run_cmd import export_harbor, rerun_failed, run, run_all, trigger_eval
from agent_skill_eval.cli.suite_cmd import init, list_suites, validate, validate_all
from agent_skill_eval.discovery import (
    DISCOVERY_IGNORED_DIRS,
    _discover_eval_suites,
    _discover_skills,
    _skill_eval_pairs,
)
from agent_skill_eval.graders import LLMGrader
from agent_skill_eval.reports import (
    _benchmark_rows,
    _print_html_report,
    _print_markdown_report,
    _print_run_all_html,
    _print_table_report,
    _run_all_rows,
)

__all__ = [
    "AGENT_CHOICES",
    "CODEX_SANDBOXES",
    "DISCOVERY_IGNORED_DIRS",
    "LLMGrader",
    "_append_manifest_rerun_context",
    "_benchmark_rows",
    "_cleanup_iteration",
    "_cleanup_manifest",
    "_discover_eval_suites",
    "_discover_skills",
    "_failed_rerun_commands",
    "_grade_cmd",
    "_grader_candidate_overlap",
    "_grader_settings",
    "_ops_cmd",
    "_parse_agent_models",
    "_parse_agent_type_options",
    "_resolve_cli_profile",
    "_print_html_report",
    "_print_markdown_report",
    "_print_run_all_html",
    "_print_table_report",
    "_report_cmd",
    "_run_all_rows",
    "_run_cmd",
    "_skill_eval_pairs",
    "_suite_cmd",
    "_validate_codex_sandbox",
    "app",
    "archive_run",
    "cleanup",
    "compare",
    "console",
    "diagnose",
    "doctor",
    "export_harbor",
    "grade",
    "init",
    "list_suites",
    "main",
    "portfolio",
    "report",
    "report_all",
    "rerun_failed",
    "run",
    "run_all",
    "status",
    "trigger_eval",
    "validate",
    "validate_all",
]
