# Reading results

Every run writes plain JSON artifacts next to the agent output. This page
explains the layout, the metrics that matter (pass rates, pass^k, trigger
rate, cost), and how to debug a failure. Short versions of the `report`,
`status`, and `compare` commands are at the end.

### Workspace layout

```
eval-workspace/
└── <skill>-workspace/
    └── iteration-1/
        ├── evals_meta.json          # eval definitions, selected filters, skill_hash (used by `grade`)
        ├── cleanup.json             # manifest of artifacts created by this run
        ├── benchmark.json           # aggregate stats per (agent, config)
        ├── summary.json             # one-file run summary (used by `status`)
        ├── progress.jsonl           # live per-run events; tail -f during the run
        └── eval-<id>/<agent>/<config>/   # config = with_skill | without_skill
            ├── run-N/               # only when --runs > 1
            ├── outputs/
            │   ├── output.txt       # final agent output
            │   ├── stdout.log / stderr.log
            │   ├── post_grade_hooks.json   # only with --post-grade-command
            │   └── pre_state.json / post_state.json
            ├── timing.json          # tokens (incl. non-cached/reasoning splits), duration, exit_code, timed_out, retries, budget verdict
            ├── grading.json         # per-assertion results
            ├── trajectory.json      # normalized lifecycle events for this run
            └── run_meta.json        # agent, with_skill, run_index, model, side_effect_level, skill_hash, CLI/harness versions, ...
```

### grading.json

```json
{
  "assertion_results": [
    {
      "text": "A new git branch was created",
      "passed": false,
      "method": "deterministic",
      "skipped": false,
      "evidence": "No new branch appeared in this run. current_branch='main'"
    }
  ],
  "summary": {"passed": 2, "failed": 1, "skipped": 0, "total": 3, "pass_rate": 0.667}
}
```

To debug a failure: find `"passed": false` entries, read `evidence`, compare `pre_state.json`/`post_state.json`, then check `outputs/output.txt` for the agent's full response. Or just run `agent-skill-eval report --show-evidence`.

### Skill-centric metrics

`benchmark.json` and `summary.json` answer more than "did it pass":

- `pass_rate` is the mean per-run pass rate. `pass_hat_k` is the stricter
  per-case metric: **all k attempts pass**. It has a Wilson interval, the case
  count, and the number of skipped assertions. `pass_at_k` ("any attempt
  passes") is kept next to it.
- `stats.tokens`, `stats.cost_usd`, and `stats.time_seconds` carry `median` and
  `p90` next to `mean`, so a change that keeps correctness but doubles cost or
  time is visible.
- `summary.tag_pass_rates` reports pass rates per case tag: `correctness`,
  `skill_effect`, or `judge`. Untagged cases default to `correctness`.
- `summary.trigger_rate` splits positive cases from negative controls
  (`should_trigger: false`). `unknown` is reported separately and never counted
  as "did not trigger".
- `summary.out_of_workspace` counts runs whose ATIF tool calls touched paths
  outside the task workdir, with examples. It is a leak signal inside the
  sandbox, not a hard failure. ATIF lives in the agent's log directory, so a
  hostile agent can forge it. Treat trigger and out-of-workspace numbers as
  signals, not as hard scores; the importer checks the trajectory's agent name.
- Runs with 0 output tokens, an invalid Harbor reward, or an agent-side
  exception are errors, never scores. They appear in `summary.errors`.

### Iterating on a skill

1. `agent-skill-eval run ...` → 2. `agent-skill-eval report --show-evidence` → 3. edit SKILL.md → 4. `agent-skill-eval run --iteration 2 ...` → 5. `agent-skill-eval compare --workspace ... 1 2`

### Comparing agents: reading with/without-skill deltas

Run several agents in one invocation and every agent gets its own baseline comparison:

```bash
agent-skill-eval run \
  --skill ./skills/fix-failing-tests \
  --evals ./examples/fix-failing-tests/evals/evals.json \
  --agent claude-code --agent-model claude-code=claude-haiku-4-5-20251001 \
  --agent opencode --agent-model opencode=deepseek/deepseek-v4-flash:free \
  --runs 3

agent-skill-eval report --workspace ./eval-workspace/fix-failing-tests-workspace --format markdown
```

The report shows one row per (agent, config) and a delta per agent (numbers below are illustrative):

| Configuration | Pass Rate | Full Pass / pass@k | Time (s) | Tokens | Cost (USD) |
| --- | --- | --- | --- | --- | --- |
| claude-code_with_skill | 91.7% +/- 14.4% | 67% (k=3) | 41.2 +/- 8.0 | 1840 +/- 312 | 0.0042 +/- 0.0011 |
| claude-code_without_skill | 58.3% +/- 14.4% | 33% (k=3) | 52.7 +/- 12.1 | 2410 +/- 405 | 0.0058 +/- 0.0019 |
| opencode_with_skill | 83.3% +/- 0.0% | 67% (k=3) | 64.9 +/- 9.3 | 2980 +/- 220 | 0.0000 +/- 0.0000 |
| opencode_without_skill | 50.0% +/- 25.0% | 33% (k=3) | 71.5 +/- 15.8 | 3340 +/- 510 | 0.0000 +/- 0.0000 |

**Delta (with_skill - without_skill):**

- `claude-code`: pass rate +33.3%, time -11.5s, tokens -570, cost -0.0016 USD
- `opencode`: pass rate +33.3%, time -6.6s, tokens -360, cost +0.0000 USD

How to read it: the **delta rows** are the skill's measured value per agent — here the skill lifts pass rate by ~33 points on both agents *and* saves time/tokens, the strongest possible signal. A positive pass-rate delta with a large token increase means the skill works but is verbose; a near-zero delta means that agent doesn't benefit (check `report --show-evidence` to see whether it never triggered the skill). The same numbers are machine-readable in `benchmark.json`: per-config stats under `run_summary`, per-agent deltas under `deltas`, keyed by agent name.
## `report`

```bash
agent-skill-eval report --workspace <skill-workspace> [--iteration N] [--format table|markdown|html] [--show-evidence] [--failures-only]
```

`--show-evidence` prints the evidence string for every failed or skipped assertion — the state diff for deterministic checks, the judge's reasoning for LLM checks. `--failures-only` limits the per-eval detail to runs that had at least one failed assertion. `--format markdown` emits a paste-ready table; `--format html` emits a single self-contained interactive HTML file (redirect stdout to save it): each benchmark row links to the first included run section for its agent/configuration, runs expand in place, and with `--show-evidence` assertion evidence expands inside the run. With JavaScript enabled, the "Failures only" checkbox hides passing runs and eval groups with no failed run (summary tables stay visible); pass `--failures-only` when generating the file to omit passing details from the file itself. Collapsible sections work without JavaScript; the toggle does not. The file works offline and has no external assets.
## `status`

```bash
agent-skill-eval status --workspace <skill-workspace> [--iteration N]
```

Answers "what happened in the last run?" without a model call: pass rates per configuration, failed/skipped/errored runs, token totals with the cached share, total cost (or `unavailable`), budget violations, hook outcomes, and whether `cleanup.json` recorded remote side effects. Reads the iteration's `summary.json`; for runs that predate it, a reduced summary is rebuilt from the saved artifacts.

`summary.json` also reports `trigger_rate` per configuration: whether the skill was actually loaded, based on OpenCode `tool_use` events (the `skill` tool or a read of the installed `SKILL.md`) and Codex command events. Runs where the harness exposes too little telemetry are counted as `unknown` and are excluded from the rate denominator — unknown is never treated as "did not trigger". Each run records `skill_invoked` and `skill_invocation_evidence` in `run_meta.json`.
## `compare`

```bash
agent-skill-eval compare --workspace <skill-workspace> 1 2
```

Side-by-side pass rates of two iterations, per configuration, with pass-rate, time, and token deltas — the feedback loop for iterating on a SKILL.md.
## Paired per-case deltas

`benchmark.json` also carries a `paired` block per agent: for each eval case, the with-skill and without-skill pass rates (and full-pass fractions) over that case's runs, plus equal-case-weight means of the per-case deltas — split by trigger class (positive cases vs negative controls, never subtracted from each other) and by grading method (deterministic vs LLM), with an errors-as-fail sensitivity variant next to the errors-excluded headline. Reports show the delta block first, including the paired case-mean and win/loss/tie counts when available.

Below 20 paired cases no confidence interval is emitted (`inferential_enabled: false`): at that size an interval would only restate the observed range. At 20+ cases a case-resample bootstrap interval (`case_bootstrap`) for the positive-case mean delta is recorded. Headline paired means cover positive cases only; negative-control deltas are reported under `by_trigger_class` and never pooled in. Absolute with-skill pass rate measures case easiness, not skill usefulness — read the paired delta. Run-all manifests from before explicit plan counts fall back to completed runs in the Planned column.

`benchmark.json` provenance fields record the `backend` (`native`/`harbor`), the effective `grader_model`, and `judge_overlap` (whether the grader model matches a candidate model). Per-run `run_meta.json` records `backend`, `model_source`, `started_at` (UTC), and the pricing-config hash when one was supplied. Old artifacts without these fields remain readable; missing means legacy defaults.

## Regrade snapshots

Each native run records a targeted snapshot under `<config>/snapshot/` (`manifest.json` + `listing.json` + `files/`): full pre/post workspace hash listings, plus contents of the files grading actually reads (structured-assertion paths, files changed during the run, judge-visible files) under per-file/per-run caps, with every skipped file recorded by reason (`too_large`, `binary`, `secret_excluded`, `symlink`, `capped`, `missing`). Snapshot contents and persisted logs/output are scrubbed of exact credential values after grading. This is what makes `grade` able to reproduce deterministic verdicts after the workspace is deleted. Opt out with `--no-regrade-snapshot`; `--keep-workspace` (or `ASE_KEEP_WORKSPACE=1`) keeps the agent workspaces themselves for debugging. Each iteration also writes `regrade_manifest.json` indexing every run's snapshot (fingerprint hashes, captured/skipped files, redaction counts).

`grade` prefers the snapshot when one exists: structured checks read captured contents and recorded listings (`file_unchanged` compares listing hashes, `git_clean` compares recorded porcelain), state checks use recorded pre/post snapshots with no live `gh` calls, and missing evidence is **skipped, never passed or failed**. Each assertion result records `evidence_source` (`live`, `snapshot`, `git-state`, `log`, `carried`). Side-effect-contract and budget verdicts are recomputed from recorded state/timing; post-grade hook verdicts are carried forward tagged `carried`. Without grader flags, `grade` reuses the effective grader recorded in `evals_meta.json`; the first regrade preserves the original verdicts as `grading.original.json` and prints any assertions whose verdict changed. Passing `--skill`/`--evals` to `grade` warns when their hashes differ from the snapshot fingerprint. Harbor iterations preserve recorded verifier verdicts and re-judge only LLM-routed assertions.

## Resume and iteration safety

Artifacts are written atomically (temp file + rename), and each completed run ends with a `.complete.json` marker (fingerprint + token/cost totals) written last — `grading.json` alone never counts as done. Re-running into an iteration that already has results is refused with guidance; use `--resume` to continue it or `--force` to overwrite. `--resume` skips runs whose marker fingerprint fully matches (including the agent model; an unknown model refuses skipping) and only for `static`/`local-only` cases — interrupted live-level runs always re-execute rather than being assumed complete. Pre-run hooks are not re-run when any run is already complete, and an iteration lockfile prevents concurrent resumes of the same iteration.

## Cost reporting

`timing.json` records `cost_usd` per run, taken from the agent CLI itself (claude: `total_cost_usd`, opencode: per-step `cost`). When no cost is available, `cost_usd` is `null` — **unavailable, not $0.00** — and reports/`benchmark.json` show `n/a` instead of a misleading zero. Cost stats are computed only over the runs that reported a cost (`cost_runs` in `benchmark.json`, `runs_with_cost` in `summary.json`).

Codex's CLI reports token counts but no cost. To get cost numbers anyway, pass `--pricing-config pricing.json` with your provider's USD-per-token rates, keyed by the exact `--agent-model` value (fields mirror OpenRouter's pricing schema):

```json
{
  "gpt-5.4-mini": {
    "prompt": 2.5e-07,
    "completion": 2e-06,
    "input_cache_read": 2.5e-08
  }
}
```

The computed value lands in `cost_usd` with `cost_usd_source: "pricing-config"`. Cached input is billed at `input_cache_read` (falling back to `prompt`); note that codex reports `input_tokens` *including* cache reads while claude-code and opencode report them separately — the harness accounts for this per agent. `summary.json` splits the totals (`tokens.cached`, `tokens.non_cached_input`, `tokens.cached_pct`), because on long agent sessions most input tokens are cache reads and the raw `input_tokens` number wildly overstates billable spend. Each run's `timing.json` also persists `non_cached_input_tokens` (computed with that run's CLI semantics) and `reasoning_output_tokens` when the agent reports reasoning telemetry (codex `turn.completed`, opencode `step_finish`) — `null` means unreported, not zero.

One sharp edge: the claude CLI prices runs at **Anthropic list prices** regardless of the endpoint it talks to. When you route claude-code through OpenRouter (`--harness-base-url` or `ANTHROPIC_BASE_URL`), agent-skill-eval reconciles the cost by recomputing it from the run's token counts and OpenRouter's published per-model rates. `timing.json` then shows:

- `cost_usd_source`: `"cli"` (the CLI's own number), `"openrouter-pricing"` (reconciled), `"pricing-config"` (computed from `--pricing-config`), or `"cli-unreconciled"` (reconciliation failed — e.g. a short model alias like `haiku` that can't be mapped to an OpenRouter slug — so `cost_usd` is the CLI's list-price estimate and actual billing differs)
- `cost_usd_cli`: the CLI's original estimate, kept alongside the reconciled value

Pin full model IDs (`claude-haiku-4-5-20251001`, not `haiku`) to keep reconciliation working.

Token counts are harness-reported and their definitions differ per agent (cached-input accounting, reasoning splits). Compare token medians **within** one agent across arms and iterations; raw cross-agent token comparisons are apples-to-oranges, especially for Codex, whose CLI reports totals without cached separation.
