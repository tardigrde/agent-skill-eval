# Grading

Every assertion is graded by the first method that can decide it: a
deterministic code check, or an LLM judge for prose. Assertions nobody can
check are skipped, never failed. This page covers all three paths, the
judge's two API shapes, and re-grading saved runs.

## How grading works

Each assertion is graded by the first matching method:

1. **Deterministic** — code-based checks against the pre/post git state delta and run logs. No LLM involved.
2. **LLM rubric** — anything the deterministic grader doesn't recognize goes to an LLM judge with the agent output, expected output, and workspace file listing.
3. **Skipped** — if no LLM grader is configured (missing API key) or the grader errors, the assertion is marked *skipped* and excluded from the pass rate, never silently failed.

### Grader API shape

The LLM judge runs at temperature 0 and can use either API shape of an OpenAI-compatible endpoint: Chat Completions (the default) or Responses. Select with `--grader-api chat-completions|responses` on `run`, `run-all`, `grade`, and `doctor`. The endpoint suffix is stripped before the API call. The effective shape is recorded in `evals_meta.json` (`grader.api`) and in the `run-all` manifest (`grader_api`).

Shape precedence, highest first:

1. `--grader-api` flag
2. `--grader-base-url` suffix (`.../responses` or `.../chat/completions`)
3. `RESPONSES_API_BASE_URL` set (selects responses; its suffix is then stripped)
4. `AGENTIC_CHAT_BASE_URL` suffix
5. `OPENAI_BASE_URL` suffix
6. Chat Completions (default)

Model, endpoint, and key fallbacks apply only in responses mode, per variable: `RESPONSES_API_MODEL` then `AGENTIC_CHAT_MODEL`; `RESPONSES_API_BASE_URL` then `AGENTIC_CHAT_BASE_URL`; `RESPONSES_API_API_KEY` then `AGENTIC_CHAT_API_KEY`. Note the asymmetries: `AGENTIC_CHAT_BASE_URL` alone selects responses only with a `/responses` suffix, and a bare (suffix-less) `--grader-base-url` keeps its endpoint value while the env above can still select the shape. An explicit `--grader-model` always wins over the env model (pass `--grader-model ''` to disable LLM grading; the environment never overrides that). For `grade`, when no `--grader-api` flag is given, the shape recorded in the artifact's `evals_meta.json` is reused; pre-field artifacts default to Chat Completions. Keys are paired to the endpoint family: `RESPONSES_API_*`/`AGENTIC_CHAT_*` keys are only sent to those env endpoints or `api.meta.ai`. Known hosts are pinned by exact hostname: `openrouter.ai` (including the default endpoint when no base URL is configured) accepts only `OPENROUTER_API_KEY`, and `api.openai.com` accepts only `OPENAI_API_KEY`; every other base URL uses `OPENROUTER_API_KEY` / `OPENAI_API_KEY` in that order. Credential-bearing base URLs must be https unless loopback (`--allow-insecure-base-url` opts out). Skill files linking outside the skill directory are refused unless `--allow-external-skill-links` is passed.

For a Responses-only endpoint such as Meta's, set the env vars and the responses shape is used automatically when no grader flags are given:

```bash
RESPONSES_API_BASE_URL=https://api.meta.ai/v1/responses
RESPONSES_API_MODEL=muse-ember-1.1
RESPONSES_API_API_KEY=<your key>
agent-skill-eval run ...           # uses the Responses API with the env model and endpoint
```

Named profiles in `ase.toml` or `~/.config/agent-skill-eval/config.toml` (selected with `--profile <name>`) can pin a custom `grader_base_url`, `grader_model`, `grader_api`, `grader_key_file`, `grader_key_env`, and `grader_allowed_models`. The built-in `--profile opencode` profile discovers your configured OpenCode provider endpoint and API key automatically without storing any secrets in config or mutating `os.environ`.

### Judge independence

Prefer a judge model that differs from the candidate model. When the grader model matches a candidate model (provider prefix ignored, so grader `muse-ember-1.1` matches an OpenCode candidate `meta/muse-ember-1.1`), `run` and `run-all` print a warning: a same-family judge may favor its own outputs, which inflates pass rates for both arms and can mask a real skill delta. Deterministic assertions are unaffected. This is a warning, not an error — offline or single-vendor setups may have no alternative.

### Recognized deterministic assertion patterns

The deterministic grader matches assertion text against these patterns (case-insensitive):

| Pattern in assertion text | Check performed |
| --- | --- |
| `branch` + `created`/`exists`/`new` | A new branch appeared in the state diff and is checked out |
| `commit` + `created`/`exists`/`new` | A new commit appeared and is on the current branch |
| `push` + `remote`/`branch`/`pushed` | The eval-created branch was pushed AND remote HEAD matches local HEAD |
| `pr` or `pull request` | A new open PR/MR targets the eval-created branch (corroborated by `gh pr view` for GitHub when available) |
| `file exists` or `created` + a filename | File matching the backticked/quoted name exists in the workspace |
| `ran` + a command name (`npm`, `git`, ...) | Command name appears in the run logs |
| `contains` or `includes` + `"quoted"`/`` `backticked` `` text | Agent output contains the text |
| `valid json` | Agent output (or a workspace file) parses as JSON |

Anything else falls through to the LLM rubric. With `should_trigger: false`, the branch/commit/push/PR/MR checks invert: they pass only when those artifacts did **not** appear.

### Structured deterministic assertions

For checks that should never fall through to the LLM rubric, use assertion objects:

```json
{
  "type": "file_contains",
  "path": "README.md",
  "contains": "Quickstart",
  "text": "README includes a Quickstart section"
}
```

Supported `type` values are `file_exists`, `file_not_exists`, `file_contains`, `file_not_contains`, `file_unchanged`, `command_ran`, `command_not_ran`, `tests_pass`, `git_clean`, `json_path`, and `json_path_not_exists`. Common fields are `path`, `contains`, `command`, `json_path`, `equals`, and optional human-facing `text`.
## Re-grading saved outputs

```bash
agent-skill-eval grade --workspace <iteration-dir> [--recompute-benchmark]
```

Re-grades existing outputs using saved `evals_meta.json` and state snapshots. When the run captured a regrade snapshot (the native default), deterministic checks read the captured files/listings and the judge sees the same listing, file contents, and a recorded git state-diff summary — no live workspace, git, or `gh` calls are needed, and missing evidence is skipped rather than failed. Each result records `evidence_source` (`snapshot`, `git-state`, `log`, `carried`, or `live`). The first regrade preserves the original verdicts as `grading.original.json` and prints any assertion whose verdict changed. Without grader flags, the effective grader recorded at run time is reused.

With the Harbor backend, `grade` preserves recorded verifier verdicts for deterministic assertions and re-judges only LLM-routed assertions.

### Second-judge audit

To check whether a headline delta is judge-dependent, re-grade the same iteration with a different judge and compare:

```bash
agent-skill-eval grade --workspace <iteration-dir> \
  --grader-model <other-model> --recompute-benchmark
```

Compare `grading.original.json` (first judge) against the new `grading.json`, and check whether the per-agent paired delta in `benchmark.json` changes sign or materially moves. Report both judges' numbers; do not average them into an ensemble verdict. Deterministic assertions should not move — if they do, that indicates snapshot/evidence damage, not judge variance.
