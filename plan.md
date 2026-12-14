# Plan: from eval runner to trustworthy skill-usefulness measurement

Status: implemented 2026-12-14 as a stacked PR series on v0.17.2
(#41 Phase 0, #42 Phase 1, #43–#44 Phase 2, #45 Phase 5/6, #46 Phase 4,
#47 Phase 3 item 21 + this file). Each PR was adversarially reviewed and
fixed before moving on; the full suite (622 tests) passes and live
Meta-API runs verified the grader/reporting paths.
Author input: three full-suite runs (runs 1–3, both agents), two rounds of
10-subagent reviews each.

## Implementation deviations and deferred items

- Phase 1 item 11: the ≥20-case interval is a case-resample bootstrap
  (`case_bootstrap`) for the assertion-mean delta at all k, not Newcombe
  at k=1 (Newcombe targets the binary full-pass estimand). Headline
  paired means are positive-case only; the false-trigger lower bound is
  invoked/total including unknowns in the denominator.
- Phase 3: item 21 shipped snapshot-only (recorded state-diff summary in
  the judge listing). Items 22–23 remain gated: no labeled calibration
  corpus exists yet (Phase 2 regrade flips are the collection
  mechanism); the second-judge audit is documented as a recipe in
  `docs/grading.md`. Issue #31 stays open pending corpus evidence.
- Phase 4 item 28 is partial: workspace-creation retry shipped; judge
  usage capture, attempt-summed telemetry, and the suite-level pickup
  budget gate are deferred (per-case budgets already exist).
- Phase 5 items 29–30 (`reporting.py` extraction, grader-module split,
  CLI-resolution dedupe beyond `_grader_settings`) are deferred to
  opportunistic per-PR extraction per the plan's own rule; item 32
  (`ase.yaml`) stays killed until item 30 exists.
- Phase 6 item 34 Harbor lint/dry-run CI, `stop-suite` on Harbor, and
  base-image digest recording are deferred (manual/scheduled use until
  they prove non-flaky); item 33 registry/gates and item 35 discovery
  shipped.

## 1. Purpose and definition of usefulness

This tool exists to answer one question: **does this skill make this agent
better on these cases, and at what cost?**

Usefulness is reported per agent as a vector over a declared case mix, never
as a single scalar:

- paired assertion-mean delta and full-pass counts on positive cases
  (with-skill minus without-skill, equal weight per case);
- outcome delta on `should_trigger: false` cases, reported separately
  (never subtracted arithmetically);
- false-trigger lower bound (`invoked/total`) plus unknown share, per agent;
- delta median/p90 tokens, cost, and seconds (never pooled across agents);
- graded `n`, incomplete/error counts, and telemetry coverage next to
  every number.

Absolute with-skill pass rate is a case-easiness measure, not a usefulness
measure. Runs 1–3 showed with-skill arms at 95–100% everywhere while deltas
concentrated exactly where skills carry private assets (validate-config's
bundled script + rules): Codex +58 points in run 3.

## 2. Locked decisions

| # | Decision | Choice |
|---|---|---|
| D1 | Judge/candidate same model | **Warning only.** `run`/`run-all` warn when grader model matches a candidate model (provider prefix ignored). No refusal, no forced pairing. Persist the overlap flag in benchmark/summary provenance. |
| D2 | Native backend + `live-external` cases | **Warn and document.** Native stays available; runs starting `live-external` cases on the native backend print a prominent warning. Docs state Harbor is required for publishable live claims. No refusal. |
| D3 | `--codex-sandbox danger-full-access` in CI | **Refused in CI** (`CI=true` or `GITHUB_ACTIONS=true`) unless `ASE_ALLOW_CODEX_DANGER_SANDBOX=1` is also set. Outside CI it is allowed when explicit, and always recorded in `run_meta.json`. |
| D4 | Backends | Harbor = publishable path. Native = fast iteration loop, explicitly unisolated, trusted skills only. Neither deprecated. |
| D5 | Repeats | Fixed `--runs` (default 1, recommended 3 for conclusions). No adaptive stopping. |
| D6 | Published claims | No leaderboard, no certification, no badge from self-reported runs. One dated, fully-specified run per release note at most, only after Phases 1–2 below exist. |
| D7 | Change discipline | Separate PRs per concern (existing `TODO.md` rule). No big-bang refactors. Mechanical splits only, behind re-exports. |

## 3. Evidence base (why this order)

- Full-suite runs 1–3 (5 skills × all cases × both arms; runs 1–2 single
  attempt, run 3 `--runs 3`, both agents): generic-capability cases
  saturate on both agents; deltas appear only for private assets, exact
  format contracts, prohibitions, and workflow execution.
- 9 runs in run 2 died at workspace creation (shared workspace names across
  parallel suites). Fixed in PR #38; run 3 had 0 incomplete runs.
- The structured `tests_pass` grader false-failed fail→fix→pass workflows
  twice (whole-log scan, then command-segment scan defeated by agent
  prose). Fixed by last-summary-line verdict (PR #40). Lesson: heuristics
  over agent-controlled logs are fragile; prefer recorded outputs and
  deterministic re-execution where possible.
- Codex + commit-push-pr failed on environment (sandbox `.git` writes, SSH
  config), not skill content; HTTPS + `danger-full-access` + uncommitted
  fixtures recovered it to 95% with-skill.
- Token counts are not comparable across harnesses; Codex cost is `n/a`
  without a pricing config.

## 4. Roadmap

### Phase 0 — Security residues (small, specific; no new surface)

Goal: close the concrete holes reviewers found; explicitly *not* a
general hardening program.

1. **Destination-escape and symlink policy (skill/fixture install).**
   Reject copy destinations that resolve outside the workspace (the
   pre-agent, host-side write hole). Reject source files resolving
   outside the resolved skill/evals root unless
   `--allow-external-skill-links` is passed; internal symlinks are
   dereferenced and allowed. Apply the same root check in
   `content_hash` paths, not only at copy time. Surface counts
   (symlinks, executables, binaries) in `validate`/`doctor`.
2. **`safe_git_env` completion.** Strip `GIT_DIR`, `GIT_WORK_TREE`,
   `GIT_INDEX_FILE`, `GIT_SSH_COMMAND` (and relatives) inside
   `safe_git_env`. Route read/status/diff/fingerprint sites through it
   with the correct `safe.directory`. Clone/push keep global config for
   credentials but add per-command `-c core.fsmonitor= -c
   core.hooksPath=/dev/null` overrides. Block `ext::` transports for
   `source_repo` clones.
3. **Judge delimiter hardening.** Per-call random nonce delimiters for
   untrusted blocks; strip literal `<untrusted…>` occurrences
   case-insensitively (belt and braces); `repr()`-escape filenames in
   the judge file listing (newlines fake sections today). Keep the
   system-prompt instruction; document this as mitigation, not proof.
4. **Key-to-host pinning, narrowed.** Exact-hostname rules only:
   `openrouter.ai` → `OPENROUTER_API_KEY` only; `api.openai.com` →
   `OPENAI_API_KEY` only. All other bases keep today's first-present
   order (operator-chosen endpoint = consent). `urlparse().hostname`
   equality only — never substring/suffix matching on the raw URL.
5. **HTTPS-or-loopback for credential-bearing base URLs** (grader and
   harness base URLs): require `https` unless hostname is loopback
   (`localhost`, `127.0.0.0/8`, `::1`), with an explicit
   `--allow-insecure-base-url` escape hatch. Key-file-only OpenWebUI
   localhost usage is unaffected.
6. **Native agent environment (narrow).** Blanket scrubbing is rejected
   (breaks harness auth/config discovery and gives false assurance on
   an unsandboxed backend). Instead:
   - always strip grader-only variables (`RESPONSES_API_*`,
     `AGENTIC_CHAT_*`) from candidate environments;
   - document native as **trusted-skill-only** in README/docs;
   - `doctor` lists sensitive variable *names* present (never values).
7. **Native `live-external` warning (D2).** At run start, if backend is
   native and any selected case is `live-external`, print a prominent
   warning naming the cases. Docs (`docs/backends.md`,
   `docs/live-effects.md`) state Harbor is required for publishable
   live claims.
8. **`danger-full-access` CI gate (D3).** In `_validate_codex_sandbox`
   callers (run/run-all): if value is `danger-full-access` and CI is
   detected (`CI` or `GITHUB_ACTIONS` env truthy) and
   `ASE_ALLOW_CODEX_DANGER_SANDBOX != 1`, fail before any agent call
   with a message naming the env var. Record effective sandbox for
   Codex runs as `workspace-write` when defaulted (not `None`).
9. **Terminal/log injection.** Rich-escape evidence text in
   `report --show-evidence`; strip terminal escapes when persisting
   `stdout.log`/`stderr.log` (keep structured-event parsing intact).

Acceptance: unit tests per item (dest escape rejected, internal symlink
allowed, GIT_* stripped, nonce delimiter present and unique per call,
host pinning both ways, https-or-loopback matrix, CI gate on/off with
env toggle, live-external warning emitted). No behavior change for
default configurations except the narrower env strip.

### Phase 1 — Measurement integrity (reporting only; no new runs)

10. **Paired per-case reporting.** In `benchmark.json` (additive fields):
    per-agent per-case table `{eval_id, n_with, n_without,
    rate_with, rate_without, delta, full_with, full_without}`,
    wins/losses/ties counts, equal-case-weight mean of case deltas for
    assertion-mean and full-pass separately, split by grading method
    (deterministic vs LLM) and by trigger class (positive vs
    negative-control). Errors-as-fail sensitivity delta alongside
    errors-excluded delta.
11. **No inferential claims below ~20 cases.** Below that: counts and
    delta vectors only; suppress p-values/CIs (McNemar at n=5 cannot
    reach p<0.05 even for 5/0; case bootstrap at n≤5 is trapped inside
    the observed range). At ≥20 cases, enable Newcombe paired interval
    (k=1) / case-cluster bootstrap (k>1), gated in code by case count.
12. **Report layout fixes.** Delta block before config table; explicit
    Planned / Completed / Error / Incomplete / Skipped columns (fixes
    run-all "Cases" mixing units); numeric iteration sort; trend view
    gated on matching `skill_hash` + agent models with a warning
    otherwise. Apply delta-first order to Markdown too.
13. **Suite audit in `validate --strict`.** Warnings for: no
    `skill_effect`-tagged case, duplicated assertion sets across cases
    of a suite, all-LLM grading share, SKILL.md normative rules with no
    matching assertion, negative control missing. Tag shipped examples
    and `init` templates with `skill_effect` where the case measures
    skill effect (validate-config's reference-knowledge is the model).
14. **Provenance fields (additive).** `backend` on `RunMeta`/`summary`
    (`native` default for legacy), `judge_overlap` bool + grader model
    in benchmark, `model_source` (`explicit|cli-default|unknown`) where
    determinable, `started_at` UTC per run, pricing-config content hash
    when supplied. Legacy artifacts: missing = legacy defaults, never
    rejected.

Acceptance: golden-fixture tests for the paired table (unequal n,
errors-as-fail variant, negative-stratum split); HTML/markdown snapshot
tests updated for new column order; no change to grading verdicts.

### Phase 2 — Faithful regrade (#30, narrowed)

15. **Targeted snapshot, not a general one.** At the post-hook,
    pre-cleanup point, record:
    - full post-run listing: path, size, sha256, mode (hashes only);
    - contents only for files grading actually reads: structured-
      assertion paths + changed files (git status ∪ diff name list,
      captured while `.git` lives) + judge-visible files;
    - pre-run listing hashes (captured at workspace creation) so
      `file_unchanged` compares hashes, not live git.
    Caps are named constants (per-file 256 KiB, per-run ~2 MiB); every
    skipped file recorded with a reason
    (`too_large|binary|secret_excluded|symlink|capped`). Symlinks are
    never followed; cap by `stat` before reading. Snapshot contents
    pass through Phase 0 redaction (hash the redacted copy,
    `redacted: true` in the manifest).
16. **Snapshot-mode grading.** Structured checks read the snapshot;
    `git_clean` compares recorded post-state porcelain against the
    recorded pre-state (premise-dirty cases stay meaningful);
    `file_unchanged` compares listing hashes. Missing evidence yields
    **skipped**, never pass/fail. New additive `evidence_source`
    (`live|snapshot|git-state|log|carried`) on `AssertionResult`.
    Live `gh` corroboration disabled in snapshot mode.
17. **Synthetic verdicts.** Budget verdicts recomputed from
    `timing.json` + recorded budget; side-effect contract recomputed
    from `pre/post_state.json` + contract in `evals_meta.json`; hook
    verdicts carried forward tagged `carried`, deduped by
    `(method, text)` — never silently re-executed or invented.
18. **`grade` consumption.** Default grader comes from the artifact's
    recorded effective config (fixing today's default-model bug);
    warn only when an *input* fingerprint mismatches
    (`skill_hash` + canonical eval-case hash + fixture hashes),
    checked opt-in via explicit `--skill`/`--evals`, never ambient
    re-hashing of absolute paths. Grader identity is display-only in
    fingerprints. Original `grading.json` preserved as
    `grading.original.json` on first regrade; changed assertions
    printed as a diff. Harbor iterations preserve recorded verifier
    verdicts and re-judge only LLM-routed assertions.
19. **Manifest.** `regrade_manifest.json` per iteration with
    `schema_version: 1`, input fingerprint, per-file skip reasons,
    redaction counts. Opt-out flag `--no-regrade-snapshot`. Promote
    `ASE_KEEP_WORKSPACE` to a documented `--keep-workspace` flag.

Kill criteria: any secret found in a snapshot by the redaction tests,
or snapshot cost complaints → default opt-out, keep manifest-only mode.
Acceptance: deterministic verdicts reproduce exactly from snapshot
(fixture test with planted secret file, symlink, oversized file,
deleted workspace); LLM flips attributable via `evidence_source`.

### Phase 3 — Judge evidence, gated by corpus

20. **Collect the corpus first.** Mine regrade A/B flips (Phase 2 makes
    this cheap) into labeled fixtures. Gate: ≥5 concrete mis-grades
    attributable to missing state-diff, or ≥30 labeled items total.
    If the gate is not met within the phase window, close #31.
21. **State-diff to judge (only if gated in).** Capped summary from the
    existing `state_diff()` (branches, commits, changed files, dirty
    premise) in the judge prompt under untrusted framing; prioritize
    `changed_files` in `_read_workspace_files` within existing caps.
    No trajectory summary for native (lifecycle-only artifact). If
    process evidence is needed, feed a capped structured-command
    summary derived from logs (`_executed_commands`), not raw
    trajectory text.
22. **Calibration smoke gate (only if corpus is met).** ~20 frozen
    items, balanced pass/fail, including skill-style counterfactual
    pairs (identical output ± skill cues) and injection payloads.
    Reports sensitivity/specificity as a *broken-judge detector*
    (0/20 errors only bounds error ≤ ~15%). Held-out split; never tune
    the prompt on the full set. Not a certification.
23. **Second-judge audit (reporting only).** Re-grade LLM assertions
    with a diverse second judge via existing `grade` flags; report
    flip list and "delta sign flips under judge 2: yes/no", split by
    arm. No ensemble, no averaged verdicts, no κ headline.

### Phase 4 — Long-run operability (scoped, after Phase 2)

24. **Atomic writes** (`tmpfile` + `os.replace`) for all per-run and
    iteration artifacts, temps hidden from leaf-dir scans.
25. **Completion markers.** One atomic `.complete.json` per run,
    written last, carrying the Phase 2 fingerprint subset + token/cost
    totals. Existence of `grading.json` alone never counts as done.
26. **Scoped resume (opt-in `--resume`).** Same iteration only;
    fingerprint must fully match or the run re-executes (unknown
    fields such as agent `model=None` refuse skipping); iteration
    lockfile; pre-run hooks not re-run when any run is complete;
    post-grade hooks never re-run for skipped runs; interrupted
    `live-safe`/`live-external` runs are marked unknown and never
    auto-rerun. Cleanup entries rebuilt from pre/post snapshots, not
    trusted from incremental files. Run-all manifest rebuilt from
    per-suite summaries.
27. **Iteration safety.** Existing iteration with artifacts and no
    `--resume`/`--force`: warn or refuse with guidance (today silent
    overwrite leaves stale `eval-*` dirs that reports then glob).
    `progress.jsonl` appends on resume with a session marker.
28. **Retry/budget honesty.** Keep current generic retry (pristine
    guard). Add: workspace-creation retry once on infra failure;
    attempt-summed tokens/cost/duration in `timing.json`; suite-level
    cumulative budget checked at task pickup (soft gate, `None` costs
    reported as unknown count, never summed as zero); judge usage
    captured per run. No retry classification, no hard deadlines, no
    provider limiter (document `suite_concurrency × concurrency`
    multiplication; live levels default to concurrency 1 per
    `source_repo`).

### Phase 5 — Architecture, incremental only

29. Delete dead `RunConfig`. Extract report rendering
    (`reporting.py`) behind re-exports from `cli.py`; keep every
    command function and every `patch("agent_skill_eval.cli.*")` target
    in `cli.py`. Split `graders/` into deterministic/llm/credentials
    modules behind current `__init__` exports; unify
    `classify_assertion` routing with the deterministic dispatch table
    in the same step. No grader Protocol.
30. Dedupe CLI resolution inside `cli.py` (one helper feeding
    run/run-all/doctor/grade from the existing `_grader_settings`
    path). Preserve the absent/explicit/empty tri-state exactly.
    Record the decision in `docs/adr/0002-config-precedence.md`.
31. Stamp `schema_version: 1` additively on new `summary.json`,
    run-all manifests, and `evals_meta.json`. Readers: missing = v0,
    unknown future = warn-only, never reject. No typed loaders for
    dict artifacts; no migration command until a breaking change
    actually lands.
32. `ase.yaml` only after (30) exists, additive lowest precedence
    (flag > env > file > default), `run`/`run-all` only, secret-bearing
    keys rejected in file, resolved config recorded in manifest.
    Until then: killed.

### Phase 6 — Parity gate, dogfood, distribution

33. **Field registry test.** Every `EvalCase` field is classified
    `harbor-supported | harbor-rejected | deferred-to-importer`.
    `run --backend harbor` hard-errors when a case uses a
    rejected field with a non-default value (starting with
    `uncommitted_files`, until/unless the two-layer overlay lands:
    committed fixtures, then dirty overlay, with verifier baseline
    semantics defined for `git_clean`/`file_unchanged`).
    `--codex-sandbox` non-default on Harbor: error, not warn.
34. **Harbor cheap wins.** `harbor lint` + dry-run CI job on exported
    goldens (no Docker, no live runs); `stop-suite` on Harbor either
    checked between arm jobs or rejected at validation; resolved base
    image digest recorded in export manifest when Docker is available
    (tag-only with warning otherwise — no hard-coded digest).
    `import-harbor`, `run-all --backend`, and blanket source-repo
    baking remain killed/deferred (shell loop + remote checks cover
    today's needs; baking is opt-in pinned-SHA `git archive` only if
    demand appears).
35. **Own-layout discovery.** Pair suites to skills by `skill_name`
    (frontmatter/dir fallback), so `skills/` + `examples/` split
    layouts pair without a staging tree. Ambiguous names are an error
    listing candidates. Dogfood: `run-all --plan-only` and
    `validate-all` on this repo in CI; one plugin-layout fixture tree
    generated by `init --layout plugin` under `examples/` (fixture,
    not a second repo).
36. **Distribution, minimal.** `uv tool install`/`uvx` in README +
    getting-started; `project.urls.Homepage` → docs site; PyPI/CI/docs
    badges. Validate-only CI snippet + minimal
    `.pre-commit-hooks.yaml` (validate only, never paid runs).
    Generated `llms.txt` in the Pages workflow only if it is one step
    derived from nav; no hand-maintained copy. No Marketplace Action,
    no container image, no npm shim, no leaderboard/certification.

## 5. Explicitly not now

- Component ablation as a feature (manual recipe in docs instead;
  native description-only placebo arm only if a publishable claim ever
  needs it, pre-registered, never the default control).
- Adaptive repeats; trajectory-to-judge for native; multi-judge
  ensembles as default; judge cache (revisit after Phase 2 regrade
  exists); general resume and Harbor resume promises; provider
  concurrency limiter on subprocess boundaries.
- `ase.yaml` replacing flags; manifest-as-config input; typed artifact
  loaders; content-addressed storage; standalone `cli.py`/`runner.py`
  refactor projects; external plugin entry-points.
- Harbor `import-harbor`, `run-all --backend`, blanket source-repo
  baking, remote executors, per-trial scratch-repo provisioning.
- Published benchmark page/leaderboard/certification/badges; ASE as an
  installable skill; competitor comparison page; examples gallery with
  screenshots; TS rewrite or npm shim.

## 6. Sequencing and effort

Phases are PR-sized slices (existing repo rule: separate PRs per
concern). Indicative sequence:

1. Phase 0 items 1–5, 8 (security residues) — small PRs.
2. Phase 0 items 6–7 + doctor auth probes + free-first-run docs — small PRs.
3. Phase 1 items 10–14 (paired reporting, units, provenance) — reporting-only PRs.
4. Phase 2 items 15–19 (#30 in two PRs: capture, then consumption).
5. Phase 3 gate evaluation; items 20–23 only if gated in.
6. Phase 4 items 24–28 (atomic writes + markers land with Phase 2;
   resume/budget after).
7. Phase 5 item 29–31 opportunistically inside touching PRs; item 32
   only on demonstrated demand.
8. Phase 6 items 33–36.

Rough sizing at single-maintainer pace: Phase 0 ≈ 1–2 weeks of PRs,
Phase 1 ≈ 1–2 weeks, Phase 2 ≈ 2–3 weeks, Phase 3 gated ≈ 1 week if
triggered, Phase 4 ≈ 2–3 weeks, Phases 5–6 incremental. Anything that
misses its kill gate stops instead of becoming a phase.

## 7. Verification strategy

- Every phase: `uv run --extra dev pytest -q`, `ruff check`,
  `ruff format --check`, `validate-all --root examples` clean.
- Phase 2 acceptance fixture: synthetic run with a planted secret file,
  a symlink, an oversized file, an uncommitted fixture, and a deleted
  workspace; regrade must reproduce deterministic verdicts exactly,
  skip (not pass/fail) missing files, and leak no secret into snapshot
  or grading output.
- Phase 4 acceptance: kill-signal tests at each write boundary in
  `_run_single`; rerun-hook duplication test; fixture-change with
  unchanged `evals.json` must bust the fingerprint; `model=None` must
  refuse skipping.
- Field validation: after Phases 0–2 merge, re-run the full suite at
  `--runs 3` on both agents and compare against runs 1–3 only within
  the same assertion definitions; report infra-error counts alongside
  every pass rate.

## 8. Risks and kill criteria

- Snapshot secret incident or storage complaints → Phase 2 defaults to
  opt-out, manifest-only mode.
- Calibration corpus <30 labeled items by end of Phase 3 window → drop
  calibration to a 20-item smoke gate, no accuracy claims.
- State-diff A/B flips nothing correctly → revert Phase 3 item 21,
  keep corpus fixtures as documentation.
- Resume hook/side-effect duplication incident → restrict resume to
  `static` only.
- Harbor lint/dry-run flakes in CI → keep manual/scheduled, never a PR
  gate.
- Any phase whose PR grows past ~500 changed lines: split it before
  review, per repo convention.

## 9. Open items deliberately left open

- Replacement judge model preference (D1 is warning-only; choosing a
  default pairing is a user decision deferred until calibration data
  exists).
- Whether `uncommitted_files` gets a real Harbor overlay (Phase 6,
  item 33) — decided by demand, not by default.
- Whether ASE ever becomes a benchmark publisher (Phase 6 gate:
  Phases 1–3 done, rerun cadence and budget accepted explicitly).
