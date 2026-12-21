# AGENTS.md

## Project

Python CLI framework (`agent-skill-eval`) for evaluating agent skills across OpenCode, Claude Code, and Codex. Uses Typer, Pydantic, OpenAI SDK, and Rich.

## Quick commands

```bash
# Install (editable + dev deps)
uv pip install -e ".[dev]"

# Run tests
uv run --extra dev pytest -q

# Lint + format check (CI runs both)
uv run --extra dev ruff check src/ tests/
uv run --extra dev ruff format --check src/ tests/

# Run all checks before committing
uv run --extra dev ruff check src/ tests/ && uv run --extra dev ruff format --check src/ tests/ && uv run --extra dev pytest -q
```

## Architecture

```
src/agent_skill_eval/
├── cli/              # Typer CLI package (app, run_cmd, grade_cmd, report_cmd, suite_cmd, ops_cmd)
├── backends/         # ExecutionBackend protocol + native and harbor backends
├── config/           # ase.toml profiles and OpenCode provider discovery
├── runner.py         # EvalRunner orchestrates eval execution
├── graders/          # registry, deterministic, llm_judge (public facade in __init__.py)
├── harnesses/__init__.py # Agent harnesses (opencode, claude-code, codex, fake)
├── reports/          # junit, metrics, table, markdown, html, diagnose
├── harbor/           # Harbor task generation, export, import, verifier
├── trigger_eval.py   # Skill trigger precision/recall evaluator
├── models.py         # Pydantic models for eval config
├── git_state.py      # Pre/post git/PR state snapshots
├── skills.py         # Skill installer
└── workspace.py      # Workspace creation (fresh git init or clone)
```

- Entry point: `agent_skill_eval.cli:app` (registered as `agent-skill-eval` console script)
- Package layout: `src/agent_skill_eval/` (hatchling build, wheel packages `src/agent_skill_eval`)
- The `fake` harness (used in tests) is a no-op agent that produces deterministic output

## Testing

- Tests live in `tests/unit`, `tests/cli`, `tests/harbor`, and `tests/e2e`, grouped by domain
- Fixtures live in `tests/fixtures/` — skills and evals JSON used by smoke tests
- `test_cli_smoke.py` is the integration test: runs full `run -> report -> init` cycle with `--agent fake`
- Tests use `tmp_path` for workspace isolation; no shared state
- Shared fixtures in `tests/conftest.py` (`_init_git_workspace`, `grader`, `evals_path`)

## Conventions

- Python 3.12+ required (`requires-python = ">=3.12"`)
- Ruff config: `line-length = 120`, rules `["E", "F", "I"]`
- All imports use `from __future__ import annotations`
- Pydantic v2 models throughout
- CLI uses Typer with `CliRunner` for testing
- `.env` file loaded via `python-dotenv` (not committed)

## Key gotchas

- Default grader model `deepseek/deepseek-v4-flash` is a valid OpenRouter model. Override with `--grader-model` or set a real model.
- `graders/__init__.py` is a facade; keep re-exports stable because tests monkeypatch through it
- `harnesses/__init__.py` has a dead `cost_usd` read at line ~140 (no-op code)
- `compute_benchmark` returns `delta=null` for multi-agent runs; use the per-agent `deltas` map
- Workspace paths must contain literal `with_skill`/`without_skill` substrings or grading breaks silently
- `uv.lock` is gitignored — not tracked in version control
