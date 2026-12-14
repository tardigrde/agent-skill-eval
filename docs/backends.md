# Backends: native and Harbor

Every run uses one of two backends. The native runner is fast and runs on
your machine with no isolation. Harbor puts each trial in its own container
with a separate verifier. Use Harbor for numbers you publish. Use native
while you iterate.

| Backend | Isolation | Best for |
| --- | --- | --- |
| `harbor` (recommended) | One container per trial, a separate verifier, network policy, native skill install | Numbers you publish or compare |
| `native` | Host workspace, no isolation | Fast iteration on your own machine |

Harbor is the recommended backend because host isolation is not optional for a
skill benchmark. A public proof run on 2026-11-14 found five failures in the
native runner:

1. A no-skill agent walked up from its workspace and read the vendored
   `SKILL.md`, `evals.json`, and the grader.
2. An agent read sibling workspaces through its tool's shared snapshot store.
3. An agent fetched the skill from the internet and installed it globally. The
   install leaked into later runs.
4. Two arms shared `/tmp`.
5. Agent startup failures were graded as false zeros.

PR #16 fixed what the runner could fix. Isolation is Harbor's job: one container
per trial, tests uploaded only after the agent phase, a separate verifier by
default, and `no-network` during the agent run with an inference-host allowlist.

The native runner stays as the quick mode. It is faster to debug, but it is
**not isolated**. Do not use it for results you intend to publish.

Treat native as **trusted-skill-only**: the agent runs on your host with
your credentials available, so only run skills you trust on it. Grader-only
variables (`RESPONSES_API_*`, `AGENTIC_CHAT_*`) are stripped from candidate
environments, but that is not isolation — use Harbor for untrusted skills
and for any publishable claim. Starting `live-external` cases on native
prints a warning naming those cases; Harbor is required for publishable
live claims.
## `export-harbor`

```bash
agent-skill-eval export-harbor \
  --skill <skill-dir> --evals <evals.json> --out <dir> \
  [--base-image python:3.12-slim] [--workdir /app] [--force]
```

Writes one Harbor task per eval case. Each task has `task.toml`, `instruction.md`, an `environment/` with committed fixtures, and a `tests/` directory with the deterministic grader and a baseline manifest. Forced-invocation cases get a `__with` and a `__without` variant, so the with-skill prompt prefix never leaks into the baseline.

`run --backend harbor` calls the exporter for you. Use `export-harbor` directly when you want to inspect or lint the tasks first:

```bash
for task in <dir>/tasks/*/; do harbor lint "$task"; done
```

Default lint passes. `harbor lint --select ALL` is stricter: it flags unpinned
base images (`unpinned-image`) and a root agent user (`root-agent`). Pin
`--base-image` by digest and add a non-root user to the image if your policy
requires those rules.
