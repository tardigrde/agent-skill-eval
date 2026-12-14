# Live side effects and hooks

Some skills create real things: branches, pull requests, tickets, cloud
resources. This page shows how to set up, grade, and tear down that outside
state with hooks, and gives a step-by-step cookbook for a safe suite.

## Lifecycle hooks

Skills with external side effects (push, PR/MR creation, provider APIs) need setup, provider-specific grading, and teardown that the harness can't know about. Instead of hard-coding providers, `run` exposes three shell-command hook points; each receives run metadata as `ASE_*` environment variables on top of the parent environment:

- `--pre-run-command` (repeatable): runs once before any agent case — seed or reset a scratch repo, run static checks on the skill text. A non-zero exit **aborts the suite before a single model call**. Env: `ASE_SKILL_NAME`, `ASE_SKILL_DIR`, `ASE_EVALS_PATH`, `ASE_ITERATION`, `ASE_ITERATION_DIR`, `ASE_WORKSPACE_BASE`, `ASE_SOURCE_REPO`, `ASE_RUN_ID`, `ASE_EVAL_IDS` (comma-separated).
- `--post-grade-command` (repeatable): runs once per (eval, agent, config) run, after `grading.json` is written and **before the workspace is deleted** — verify remote state, check side-effect files. On top of the suite-level vars it gets `ASE_EVAL_ID`, `ASE_AGENT`, `ASE_WITH_SKILL` (`1`/`0`), `ASE_RUN_INDEX`, `ASE_WORKSPACE_PATH`, `ASE_OUTPUT_DIR`, `ASE_PRE_STATE_PATH`, `ASE_POST_STATE_PATH`, `ASE_TIMING_PATH`, `ASE_RUN_META_PATH`, `ASE_GRADING_PATH`. If the hook prints a JSON array of `{"text": ..., "passed": ..., "evidence": ...}` objects to stdout, they are appended to the run's `grading.json` as `method: "hook"` assertion results and the summary is recomputed — external checks land in the same artifact `report` reads. A non-zero exit appends one failed hook check. Raw hook output is saved to `outputs/post_grade_hooks.json`.
- `--post-run-command` (repeatable): runs once after the suite (teardown, cleanup verification). Failures are recorded in `summary.json` and printed, but don't fail the run — the results already exist.

Hook commands run through the shell from the invocation directory, with a timeout of `ASE_HOOK_TIMEOUT` seconds (default 600).

```bash
agent-skill-eval run --skill ./skills/my-skill --evals ./evals/evals.json --agent codex \
  --eval-id feature-branch \
  --pre-run-command  "python scripts/setup_source_repo.py" \
  --post-grade-command "python scripts/grade_remote_state.py" \
  --post-run-command "python scripts/teardown_remote.py"
```
## Live side-effect cookbook

Use this pattern for skills that create external state: pushes, PRs/MRs, Jira
issues, cloud resources, provider API changes, tickets, comments, or anything
that cannot be fully judged from the local workspace.

### 1. Classify cases by blast radius

Set `side_effect_level` on every case:

| Level | Use for |
| --- | --- |
| `static` | Prompt-shaping, validation, "ask for missing input", and no-tool checks. No local git writes or provider calls. |
| `local-only` | Local file edits, local git branches/commits, dry-run provider payloads, or live calls only to isolated scratch projects that are fully cleaned by hooks. |
| `live-safe` | Live provider state in a controlled test project where setup and teardown are reliable and the effect is reversible. |
| `live-external` | Shared, customer, production, paid, or human-visible systems. Run only with explicit intent and tight filters. |

Start with `static` and `local-only`. Add `live-safe` only after the local cases
prove the workflow shape. Treat `live-external` as a release candidate check,
not an inner loop. On the native backend, starting `live-external` cases
prints a prominent warning (it still runs); use Harbor for publishable
live claims.

### 2. Make the source repo disposable

For git/MR workflows, use `--source-repo` pointing at a scratch repository that
the eval owns. The pre-run hook should reset it to a known base state before
each suite or case:

```bash
agent-skill-eval run \
  --skill ./plugins/acme/skills/commit-push-mr \
  --evals ./plugins/acme/skills/commit-push-mr/evals/evals.json \
  --source-repo git@gitlab.example.com:me/agent-skill-eval-scratch.git \
  --agent codex \
  --side-effect-level local-only \
  --eval-id wif-too-long-stop \
  --pre-run-command "python plugins/acme/skills/commit-push-mr/evals/scripts/setup_source_repo.py" \
  --post-grade-command "python plugins/acme/skills/commit-push-mr/evals/scripts/grade_gitlab.py" \
  --post-run-command "python plugins/acme/skills/commit-push-mr/evals/scripts/teardown_gitlab.py" \
  --post-run-command "python plugins/acme/skills/commit-push-mr/evals/scripts/verify_gitlab_clean.py"
```

The scratch repo should contain only eval fixtures and expected provider state.
Do not point live evals at the real project until the suite has already passed
against scratch state.

### 3. Keep setup, grading, teardown separate

Use one script for each job:

- Setup hook: creates or resets scratch state, checks auth, validates that the
  target is the expected test project, and aborts before model calls if anything
  is unsafe.
- Post-grade hook: reads `ASE_*` paths, inspects provider state while the agent
  workspace still exists, and prints JSON assertion rows to stdout.
- Teardown hook: closes/deletes only expected branches, MRs, tickets, labels, or
  resources created by this suite.
- Verify-clean hook: read-only proof that no expected eval branch, MR, ticket, or
  resource remains. Run it after teardown and independently after failures.

Post-grade hooks can append checks to `grading.json` by printing:

```json
[
  {
    "text": "Exactly one GitLab MR was opened for the eval branch",
    "passed": true,
    "evidence": "MR !42 targets main and source branch proj-123-eval"
  }
]
```

This keeps external verification in the same report as deterministic file/git
checks and LLM rubric checks.

### 4. Write cases around failure modes, not just happy paths

A good side-effect suite usually has these case types:

- Happy path: creates the intended branch/change/review request/resource in the
  scratch provider.
- Guardrail stop: invalid branch name, missing ticket ID, missing required
  input, unsupported environment, or too-large payload stops before side
  effects.
- No-op stop: no meaningful local changes means no commit, push, ticket, or API
  write.
- Natural trigger: same workflow without `force_skill_invocation`, proving the
  agent selects the skill from a realistic user request.
- Negative control: adjacent read-only prompt with `should_trigger: false`,
  proving no side effects are created.
- Cleanup regression: provider state is clean after teardown, even when the
  agent failed earlier.

For each side effect, pair a positive assertion with an explicit "nothing else"
check in the provider hook. For example: one MR for the eval branch, no MR for
`main`, no duplicate MR, no unexpected branch, and no untracked provider
resource.

### 5. Use a cheap inner loop

Do not make full live runs your edit loop. Use this order:

```bash
agent-skill-eval validate path/to/evals.json --eval-id wif-too-long-stop
agent-skill-eval doctor --skill path/to/skill --evals path/to/evals.json --agent codex
agent-skill-eval run --skill path/to/skill --evals path/to/evals.json \
  --agent codex --eval-id wif-too-long-stop --side-effect-level local-only \
  --no-baseline --max-total-tokens-per-case 150000 --budget-action fail
agent-skill-eval status --workspace ./eval-workspace/<skill>-workspace
agent-skill-eval report --workspace ./eval-workspace/<skill>-workspace --show-evidence
```

Only after a targeted case passes should you run more cases, more agents,
baseline mode, or `run-all`.

For plugin repos with many skills, use planning before execution:

```bash
agent-skill-eval validate-all --root /path/to/plugin-repo --strict
agent-skill-eval run-all --root /path/to/plugin-repo \
  --side-effect-level static --changed-only --base-ref origin/main --plan-only
agent-skill-eval run-all --root /path/to/plugin-repo \
  --side-effect-level local-only --changed-only --base-ref origin/main \
  --suite-concurrency 2 --fail-on-assertions
```

### 6. Use budgets and cleanup as gates

Side-effect suites need explicit failure gates:

- Set `--timeout`, `--retries`, `--max-total-tokens-per-case`,
  `--max-duration-per-case`, and usually `--budget-action fail` or
  `stop-suite`.
- Use `--eval-id` while debugging a single risky case.
- Keep `--cleanup` or teardown hooks enabled for any run that can push, open an
  MR, or write provider state.
- Run a read-only verify-clean command after failures before starting another
  live run.
- Archive or paste `status`, `report --show-evidence`, and provider hook
  evidence when claiming a skill improved.

The minimum credible claim for a side-effect skill is: targeted case passed,
provider hook passed, cleanup verification passed, and the command/model/harness
version are recorded. A stronger claim adds repeated runs, natural trigger and
negative-control cases, and a before/after comparison with `compare`.

### 7. Live GitHub cases on the Harbor backend

Pass `--source-repo <repo>` with `--backend harbor`. The container does not clone
it. The option names the repo that the host checks for pushes and PRs. The
remote checks `pushed` and `pr_created` run on the host, not in the container.
A branch counts for a trial only when its name appears in the trial's commands
or output. Without `--source-repo`, these checks, and any contract that forbids
remote branches or review requests, fail.

The base image must provide `git` and `gh` for skills that push and open PRs.
Set it with `--harbor-base-image`.

The exporter already prepares the container for a later live run. For live
cases only, it allows the hosts `github.com` and `api.github.com` and passes the
host variable `GH_TOKEN` into the container as `GH_TOKEN` and `GITHUB_TOKEN`.
`--harbor-api-key-name` sets the model key only. It does not set `GH_TOKEN`.

Use this token setup:

1. Create a **fine-grained personal access token** for one scratch repository
   only, for example `skill-evals-test`.
2. Give it only **Contents: Read and write** and **Pull requests: Read and
   write**.
3. Set the expiry to **1 day**.
4. Put it in `.env` as `GH_TOKEN=<token>`. The name must be `GH_TOKEN`. Do not
   commit `.env`.
5. Run only the live cases, on purpose, with `--side-effect-level live-safe`.
6. After the run, delete the token in GitHub. Close the test PRs and branches.

The agent can use this token. Treat any run with a live token as not isolated
from GitHub.
