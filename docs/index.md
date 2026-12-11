# agent-skill-eval

**You wrote a `SKILL.md`. Does it make your agent better? This tool answers with data.**

It installs your skill into a fresh workspace. It runs the real agent CLIs you use every day — Claude Code, Codex, and OpenCode. It runs each test prompt twice: once with your skill, once without. It grades the results and reports the difference: pass rates, reliability over repeated runs (pass^k), token cost, time, and whether the agent triggered your skill at all.

## Start here

1. [Getting started](getting-started.md) — install, your first eval, examples, doctor
2. [Writing evals](evals.md) — the `evals.json` format, fixtures, trigger controls
3. [Grading](grading.md) — deterministic checks, the LLM judge, both API shapes, re-grading
4. [Backends](backends.md) — native vs Harbor, and when each is safe to trust
5. [Running evals](running.md) — `run` and `run-all`, budgets, targeted reruns, cleanup
6. [Reading results](results.md) — artifacts, pass^k, trigger rate, cost, debugging failures
7. [Live side effects](live-effects.md) — hooks and the cookbook for skills that touch live systems
8. [CLI reference](cli-reference.md) — every command on one page

Design record: [ADR 0001 — Harbor backend](adr/0001-harbor-backend.md).

The [repository README](https://github.com/tardigrde/agent-skill-eval) has the same front door plus install details and the example-skill table.
