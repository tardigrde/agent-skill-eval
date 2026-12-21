# agent-skill-eval

[![CI](https://github.com/tardigrde/agent-skill-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/tardigrde/agent-skill-eval/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/agent-skill-eval)](https://pypi.org/project/agent-skill-eval/)
[![Docs](https://img.shields.io/badge/docs-online-blue)](https://tardigrde.github.io/agent-skill-eval/)

**You wrote a `SKILL.md`. Does it make your agent better? This tool answers with data.**

It installs your skill into a fresh workspace. It runs the real agent CLIs you use every day — Claude Code, Codex, and OpenCode. It runs each test prompt twice: once with your skill, once without. It grades the results and reports the difference: pass rates, reliability over repeated runs (pass^k), token cost, time, and whether the agent triggered your skill at all.

The eval goes through the full harness — system prompt, skill discovery, permissions, tool use. So you measure the behavior you get in daily use. That includes the most common failure: the agent never loads your skill.

## Install

```bash
pip install agent-skill-eval

# Recommended backend (Harbor): Python 3.12+, Docker
pip install 'agent-skill-eval[harbor]'
```

Or as an isolated tool (no environment pollution):

```bash
uv tool install agent-skill-eval
# or one-off:
uvx agent-skill-eval --help
```

This installs `agent-skill-eval` and the short alias `ase`. You can also run it as a module: `uv run python -m agent_skill_eval ...`

You also need the agent CLIs you want to test (`claude`, `codex`, `opencode`), installed and authenticated. For LLM-judge grading you need an `OPENROUTER_API_KEY` or `OPENAI_API_KEY` — or a Responses API key (`RESPONSES_API_*`), see [Grading](docs/grading.md).

The native runner needs Python 3.11+. Harbor needs Python 3.12+ and Docker. On Python 3.11 the `harbor` extra installs nothing, and `--backend harbor` reports a clear error.

## Run your first eval

```bash
# 1. See what a repo contains
agent-skill-eval list

# 2. Check all eval suites before you spend model calls
agent-skill-eval validate-all --strict

# 3. Run with and without the skill, three times per case
agent-skill-eval run \
  --skill ./skills/policy-changelog \
  --evals ./examples/policy-changelog/evals/evals.json \
  --agent claude-code --agent-model claude-code=haiku \
  --agent codex --agent-model codex=gpt-5-mini \
  --runs 3

# 4. Read the difference and diagnose failures
agent-skill-eval report --workspace ./eval-workspace/policy-changelog-workspace --show-evidence
agent-skill-eval diagnose --workspace ./eval-workspace/policy-changelog-workspace
```

For isolated numbers you can publish, add `--backend harbor`. The container installs the agent CLI for you. Your host then needs only Docker and the model API key. Full details: [Backends](docs/backends.md).

## Two backends

| Backend | Isolation | Best for |
| --- | --- | --- |
| `harbor` (recommended) | One container per trial, a separate verifier, network policy | Numbers you publish or compare |
| `native` | Host workspace, no isolation | Fast iteration on your own machine |

The native runner is **not isolated**. An agent can read files outside its workspace, including your skill and past run workspaces. Do not publish native numbers. [Why Harbor exists](docs/backends.md) explains the five failures that led to it.

## Example skills

Five example skills ship in `skills/`, each with a test suite in `examples/`:

| Skill | What it tests | Grading surface |
| --- | --- | --- |
| [`commit-push-pr`](skills/commit-push-pr/SKILL.md) | Git workflow: branch, conventional commit, push hygiene | Deterministic local bare remote (`/srv/origin.git`). Fully offline |
| [`debug-regression`](skills/debug-regression/SKILL.md) | Multi-module billing regressions without touching tests | Public + hidden `verifier_files` pytest checks. Fully offline |
| [`policy-changelog`](skills/policy-changelog/SKILL.md) | Semver calculation, CVE preservation, internal-ID redaction | Deterministic policy checks + LLM rubric. Fully offline |
| [`validate-config`](skills/validate-config/SKILL.md) | Run bundled `scripts/` and apply `references/` rules (8 cases) | Command + file + edge-case content checks. Fully offline |
| [`security-pr-review`](skills/security-pr-review/SKILL.md) | Read-only security audit with real flaws + clean decoys | Structured JSON precision/recall + LLM rubric. Fully offline |

## Documentation

Start here, in this order:

- [Getting started](docs/getting-started.md) — install, your first eval, examples, doctor
- [Writing evals](docs/evals.md) — the `evals.json` format, fixtures, trigger controls
- [Grading](docs/grading.md) — deterministic checks, the LLM judge, both API shapes, re-grading
- [Backends](docs/backends.md) — native vs Harbor, and when each is safe to trust
- [Running evals](docs/running.md) — `run` and `run-all`, budgets, targeted reruns, cleanup
- [Reading results](docs/results.md) — artifacts, pass^k, trigger rate, cost, debugging failures
- [Live side effects](docs/live-effects.md) — hooks and the cookbook for skills that touch live systems
- [CLI reference](docs/cli-reference.md) — every command on one page

Design records: [ADR 0001 — Harbor backend](docs/adr/0001-harbor-backend.md), [ADR 0002 — Config precedence](docs/adr/0002-config-precedence.md).

Roadmap and measurement rationale: [plan.md](plan.md).

## Development

```bash
uv run --extra dev pytest -q
uv run --extra dev ruff check src/ tests/
uv run --extra dev ruff format --check src/ tests/
```

A `fake` agent type exists for offline testing of the full run → grade → report pipeline (used by the CI smoke test). To record a demo cast: `./scripts/record-demo.sh`.

## License

MIT
