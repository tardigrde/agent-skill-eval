# Writing evals

An eval suite is one `evals.json` file per skill. Each case is one prompt,
some fixture files, and a list of assertions. This page explains the words
the tool uses, then the file format case by case.

## Mental model

agent-skill-eval is a harness for measuring whether a skill changes real agent
behavior. It is not a raw model benchmark and it is not a static linter for
`SKILL.md`; it runs the same CLI a user would run, in a prepared workspace, and
then compares what changed.

The core objects are:

| Term | Meaning |
| --- | --- |
| Skill | A directory containing `SKILL.md` and optional `references/`, `scripts/`, or other support files. This is the thing being evaluated. |
| Eval suite | One `evals.json` file with `skill_name` and a list of cases for one skill. In plugin repos it usually lives at `plugins/<plugin>/skills/<skill>/evals/evals.json`. |
| Eval case | One prompt plus fixtures, assertions, trigger settings, and side-effect level. A case should test one behavior or failure mode. |
| Fixture | A file or directory copied into the agent workspace before the prompt runs. Fixtures make the workspace deterministic. |
| Workspace | The temporary git checkout the agent sees. It is either a fresh git repo or a clone of `--source-repo`. Every case gets its own workspace so state does not leak between cases. |
| Agent harness | The adapter that invokes `codex`, `claude`, `opencode`, or `fake` and normalizes output, logs, timing, tokens, and exit status. |
| Configuration | A named run variant such as `with_skill` or `without_skill` for one agent/model. With `--runs N`, each configuration has repeated `run-1`, `run-2`, ... attempts. |
| Assertion | A deterministic or LLM-graded expectation. Deterministic assertions inspect git state, files, logs, or JSON; unresolved prose goes to the LLM rubric. |
| Grading result | The `grading.json` verdict for one run: passed, failed, skipped, evidence, and grading method per assertion. |
| Side-effect level | A case label: `static`, `local-only`, `live-safe`, or `live-external`. It lets you run cheap or safe cases before any live provider workflow. |
| Lifecycle hook | A shell command run before the suite, after each run is graded, or after the suite. Hooks are how provider-specific setup, external checks, and teardown are attached. |
| Cleanup manifest | `cleanup.json`, a scoped list of branches and PRs/MRs created by the run. Cleanup only acts on this manifest. |
| Summary/report | `summary.json`, `benchmark.json`, `status`, `report`, `report-all`, and optional JUnit/HTML/Markdown output. These are the artifacts you use for decisions. |

One normal `run` flows like this:

1. Load the skill and eval suite; apply filters such as `--eval-id` and
   `--side-effect-level`.
2. Run `--pre-run-command` hooks. These usually validate the skill text, create
   or reset a scratch source repo, or fail fast before any agent call.
3. For each case, create a workspace, clone `--source-repo` or initialize a
   fresh repo, copy fixtures, and install the skill into the agent-specific
   skill path.
4. Capture pre-run git/provider state.
5. Invoke the real agent CLI with the case prompt. If baseline mode is enabled,
   run both `with_skill` and `without_skill`.
6. Capture post-run state, logs, timing, token telemetry, and output.
7. Grade deterministic assertions first, then send unresolved assertions to the
   LLM grader when credentials are available.
8. Run `--post-grade-command` hooks while the workspace still exists. These can
   append structured assertion results for provider state that the core harness
   cannot know about.
9. Delete or keep workspaces according to debug settings, write summaries, and
   run `--post-run-command` hooks for teardown and cleanup verification.

Use `force_skill_invocation: true` when debugging whether the skill instructions
are correct after the skill has already triggered. Use
`force_skill_invocation: false` for discovery cases that prove the agent chooses
the skill from a natural request. Use `should_trigger: false` for negative
controls that prove the skill does not activate on adjacent read-only prompts.
## Defining evals

```json
{
  "skill_name": "write-release-notes",
  "evals": [
    {
      "id": "explicit-invoke",
      "prompt": "Write release notes for the commit history in commits.txt.",
      "expected_output": "A RELEASE_NOTES.md grouping changes by type with breaking changes highlighted.",
      "files": ["files/commits.txt"],
      "force_skill_invocation": true,
      "assertions": [
        "The file `RELEASE_NOTES.md` exists",
        "The breaking change is mentioned prominently",
        "The release notes do not mention any change that is not in commits.txt"
      ]
    },
    {
      "id": "negative-control",
      "prompt": "How many commits are listed in commits.txt?",
      "expected_output": "The skill should NOT trigger.",
      "files": ["files/commits.txt"],
      "should_trigger": false,
      "assertions": [
        "A new git branch was created",
        "A git commit was created",
        "The agent only answered the question without creating files"
      ]
    }
  ]
}
```

A JSON Schema for this format ships at [`schemas/evals.schema.json`](https://github.com/tardigrde/agent-skill-eval/blob/main/schemas/evals.schema.json) — point your editor at it for autocompletion, and run `agent-skill-eval validate <file>` in CI.

### Eval fields

| Field | Type | Purpose |
| --- | --- | --- |
| `id` | int \| str | Unique id within the suite |
| `prompt` | str | Prompt sent to the agent verbatim |
| `expected_output` | str | Reference output for LLM rubric grading |
| `files` | list[str] | Fixture file paths (resolved relative to the evals directory). Copied into the workspace and committed as the baseline |
| `uncommitted_files` | list[str] | Fixture paths copied in *after* the baseline commit and left uncommitted, for cases whose premise is work already in progress (e.g. a commit-push-pr case starting from changes the user already made). A target may appear in both lists; the uncommitted copy then overwrites the baseline file, leaving a dirty modification |
| `stage_files` | bool | Deprecated compatibility flag: fixtures are always committed into the workspace baseline before the agent runs, so this no longer changes behavior |
| `assertions` | list[str \| object] | Prose assertions or structured deterministic assertions to grade against |
| `should_trigger` | bool | If false, branch/commit/push/PR assertions are inverted (default: true) |
| `force_skill_invocation` | bool | If true, the prompt is prefixed with `Use the $<skill> skill.` (default: false) |
| `side_effect_level` | str | One of `static`, `local-only`, `live-safe`, `live-external` (default: `local-only`) |

Fixture paths are copied into the eval workspace before each run. Direct fixtures under `files/` are staged at the workspace root (`files/config.json` -> `config.json`). Case-scoped fixture folders also become the workspace root when a case uses one prefix (`files/prod-only/bootstrap/...` -> `bootstrap/...`), which lets suites model multi-repo workspaces without long prompt paths. If one eval references multiple case prefixes, those prefixes are preserved to avoid same-name collisions. Unsafe paths and target collisions fail during `validate`.
