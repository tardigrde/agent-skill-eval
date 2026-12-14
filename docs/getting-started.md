# Getting started

Install the tool, run your first eval, and see what the example skills test.
You need Python 3.11 or newer. For the Harbor backend you also need Python
3.12+ and Docker. Start here if you are new to the project.

## Installation

```bash
pip install agent-skill-eval

# Recommended: the isolated Harbor backend (Python 3.12+, Docker)
pip install 'agent-skill-eval[harbor]'
```

Or as an isolated uv tool (no environment pollution): `uv tool install agent-skill-eval`, or one-off with `uvx agent-skill-eval --help`.

The native runner supports Python 3.11+. Harbor 0.26 requires Python 3.12+ and Docker. The `harbor` extra uses a version marker, so installing it on 3.11 is a no-op and `--backend harbor` reports a clear error.

This installs two identical commands: `agent-skill-eval` and the short alias `ase`. The CLI is also runnable as a module — `python -m agent_skill_eval run ...` — which is handy when the scripts directory isn't on your `PATH` or you want to pin the interpreter (e.g. `uv run python -m agent_skill_eval`).

> **Coming soon:** subagent evals — evaluate custom subagent definitions the same way as skills, across the same harnesses.

Or from source with `uv`:

```bash
git clone https://github.com/tardigrde/agent-skill-eval
cd agent-skill-eval
uv venv && uv pip install -e ".[dev]"
```

You also need the agent CLIs you want to evaluate (`claude`, `codex`, `opencode`) installed and authenticated, and an `OPENROUTER_API_KEY` or `OPENAI_API_KEY` for LLM rubric grading; in responses mode, `RESPONSES_API_API_KEY` (then `AGENTIC_CHAT_API_KEY`) takes precedence for a responses endpoint — see [Grader API shape](grading.md#grader-api-shape). The Harbor backend installs the agent CLI inside the task container, so the host only needs Docker and the model API key.
## Check which version you run

This documentation describes the source tree it lives in. If you installed
`agent-skill-eval` from PyPI or a different Git branch, check the installed CLI
before copying a command:

```bash
agent-skill-eval --version
agent-skill-eval --help
agent-skill-eval run-all --help
```

During active development, the newest CLI flags and workflow docs may exist only
on a local feature branch until that branch is pushed and released. To use a
local checkout explicitly, run through that checkout instead of whatever command
is first on `PATH`:

```bash
uv run --project /path/to/skill-evals agent-skill-eval run-all --help
uv run --project /path/to/skill-evals python -m agent_skill_eval validate-all --root .
```

When sharing results, record the command, `agent-skill-eval --version`, agent
model, reasoning effort, and branch/commit of the harness repo. The harness also
writes most of that to `run_meta.json` and `summary.json`, but copying it into a
handoff or PR description makes stale-doc mismatches much easier to spot.
## Your first run

```bash
# 1. See what's available
agent-skill-eval list

# 2. Validate an eval suite
agent-skill-eval validate examples/write-release-notes/evals/evals.json

# 3. Run it (pin cheap models while iterating)
agent-skill-eval run \
  --skill ./skills/write-release-notes \
  --evals ./examples/write-release-notes/evals/evals.json \
  --agent claude-code --agent-model claude-code=haiku \
  --agent codex --agent-model codex=gpt-5-mini \
  --runs 3

# 4. Read the results
agent-skill-eval report --workspace ./eval-workspace/write-release-notes-workspace --show-evidence
```

For isolated, publishable numbers, run the same suite on Harbor:

```bash
agent-skill-eval run --backend harbor \
  --skill ./skills/write-release-notes \
  --evals ./examples/write-release-notes/evals/evals.json \
  --agent opencode \
  --agent-model opencode=openrouter/deepseek/deepseek-v4.1-flash \
  --runs 3 --concurrency 2
```

Harbor model strings need the provider prefix (`openrouter/...`) so Harbor can
route the key and endpoint. The task container installs the agent CLI; the host
only needs Docker and `OPENROUTER_API_KEY`.

To start a suite for your own skill:

```bash
agent-skill-eval init my-skill --template basic
```

This scaffolds `my-skill/SKILL.md` (frontmatter template), `my-skill/evals/evals.json`, and `my-skill/evals/files/` for fixtures. Templates are `basic`, `review-diff`, `commit-pr`, and `config-validator`; each includes a negative control and mostly deterministic assertions.
## Example skills

Five example skills ship with the repo, chosen to exercise different grading surfaces. The [README](https://github.com/tardigrde/agent-skill-eval/blob/main/README.md#example-skills) lists them and links to each skill. The layout is the same in every example: [`skills/`](https://github.com/tardigrde/agent-skill-eval/tree/main/skills) holds the artifact being evaluated, and [`examples/`](https://github.com/tardigrde/agent-skill-eval/tree/main/examples) holds its test cases. That split lets you test one skill against many suites, or one suite against many skill versions.
## Validate in CI (no paid runs)

Validation needs no API keys and makes no model calls, so it is safe for pull-request CI (including forks, where secrets are unavailable anyway):

```yaml
- name: Validate eval suites
  run: |
    pip install agent-skill-eval
    agent-skill-eval validate-all --root . --strict
```

Point `--root` at the directory holding your skills/evals. Paid eval runs belong in scheduled or manual workflows with secrets configured — never in the validate-only gate.

## Agent-specific details

| Agent | Command | Skill install path |
| --- | --- | --- |
| OpenCode | `opencode run --format json --dangerously-skip-permissions` | `.opencode/skills/<name>/SKILL.md` |
| Claude Code | `claude -p --output-format json --dangerously-skip-permissions` | `.claude/skills/<name>/SKILL.md` |
| Codex | `codex exec --json --sandbox workspace-write --skip-git-repo-check` | `.agents/skills/<name>/SKILL.md` (also mirrored to `.codex/skills` for older builds) |
