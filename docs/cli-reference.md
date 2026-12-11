# CLI reference

Every command in one table, then short sections for the commands that have
no detail page. Commands with a full page link to it; do not duplicate flag
lists here. Run `agent-skill-eval <command> --help` for the exact flags.

## Commands

| Command | What it does | Details |
| --- | --- | --- |
| `run` | Run one skill suite | [Running evals](running.md) |
| `run-all` | Run every paired skill/eval suite under a repo | [Running evals](running.md) |
| `report` | Summary table for one workspace | [Reading results](results.md) |
| `report-all` | Repo-level report for a `run-all` sweep | [Running evals](running.md) |
| `status` | Latest run summary, no model call | [Reading results](results.md) |
| `compare` | Side-by-side of two iterations | [Reading results](results.md) |
| `grade` | Re-grade saved outputs | [Grading](grading.md) |
| `export-harbor` | Export a suite as Harbor tasks | [Backends](backends.md) |
| `cleanup` | Remove only the branches/PRs a run recorded | [Running evals](running.md) |
| `validate` | Check one `evals.json` (schema, fixtures, ids) | below |
| `validate-all` | Check every suite under a repo | below |
| `doctor` | Preflight CLIs, skill metadata, grader credentials | below |
| `list` | Discover skills and eval suites under a directory | below |
| `init` | Scaffold a new skill + eval suite | below |
| `rerun-failed` | Print targeted rerun commands for failed sweep cases | [Running evals](running.md) |
| `archive-run` | Copy compact durable artifacts for one iteration (no model calls) | below |
| `portfolio` | Report skill portfolio coverage, size, and latest local run status | below |
## `validate`

```bash
agent-skill-eval validate path/to/evals.json [--eval-id <id>]
```

Schema check plus referenced-fixture existence, duplicate-id detection, and structured-assertion required-field/path checks. Exit code 1 on any problem (CI-friendly). `--eval-id` validates only the selected case(s) (duplicate-id detection still covers the whole file); pair it with `run --eval-id` to confirm a targeted case is well-formed before spending a model call on it.
## `validate-all`

```bash
agent-skill-eval validate-all --root path/to/repo [--format table|json]
```

Recursively validates every discovered `*/evals/evals.json` under a repo and exits non-zero if any suite is invalid. This is the CI-friendly check for plugin repos with many skills.
For plugin-style paths such as `plugins/<plugin>/skills/<skill>/evals/evals.json`, it also verifies the adjacent `SKILL.md` frontmatter and that the suite `skill_name` matches the skill directory.
## `doctor`

```bash
agent-skill-eval doctor --skill ./skills/my-skill --evals ./evals/evals.json --agent codex
```

Preflights the local agent CLI, skill frontmatter, eval suite, LLM-grader credentials, and source-repo tooling (`gh` for GitHub, `glab` for GitLab). Use it before live or expensive suites to catch missing tools and auth early. Missing `name`/`description` frontmatter fields are failures; a frontmatter `name` that differs from the skill directory name is only a warning.
## `list`

```bash
agent-skill-eval list [--root .] [--format table|json]
```

Recursively discovers eval suites (`*/evals/evals.json`) and skills (`SKILL.md`) under a directory, including plugin-style layouts such as `plugins/<plugin>/skills/<skill>/evals/evals.json`.
JSON output includes a `pairs` section showing paired skills, skills without evals, and external eval suites.
## `init`

```bash
agent-skill-eval init my-skill [--output ./examples] [--template basic|review-diff|commit-pr|config-validator]
agent-skill-eval init my-skill --layout plugin --plugin demo-plugin --output /path/to/plugin-repo
```

Use `commit-pr` for live branch/push/PR workflows, `review-diff` for read-only review skills, and `config-validator` for skills that inspect bundled config fixtures.
Use `--layout plugin` to scaffold directly into `plugins/<plugin>/skills/<skill>/evals` for Codex plugin repositories.
## `archive-run`

Copy the compact artifacts of one iteration (`summary.json`, `benchmark.json`, `cleanup.json`, `evals_meta.json`, and grading/timing files) to a new directory for keeping or sharing. Agent output is excluded by default (`--include-output` to include it) because it can contain secrets.

## `portfolio`

Report, per discovered skill, whether it has evals, how large it is, and the pass rate of its latest local run found under the workspace. Read-only; makes no model calls.
## Environment variables

- `OPENROUTER_API_KEY` / `OPENAI_API_KEY`: API key for LLM rubric grading
- `OPENAI_BASE_URL`: custom grader endpoint (defaults to OpenRouter)
- `RESPONSES_API_BASE_URL` / `RESPONSES_API_MODEL` / `RESPONSES_API_API_KEY`: Responses API grader endpoint, model, and key, used in responses mode (see [Grader API shape](grading.md#grader-api-shape) for the full precedence and key pairing). `AGENTIC_CHAT_*` with the same suffixes is accepted per-variable as a fallback in responses mode.
- `ASE_AGENT_TIMEOUT` / `ASE_AGENT_RETRIES`: harness timeout/retry defaults
- `ASE_HOOK_TIMEOUT`: lifecycle hook command timeout in seconds (default 600)
- `ASE_KEEP_WORKSPACE`: keep per-eval workspaces for debugging
