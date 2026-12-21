---
name: debug-regression
description: Investigate and fix multi-module regressions systematically by running pytest, tracing root causes across modules without altering test expectations, verifying with pytest, and writing REGRESSION_REPORT.md.
license: MIT
compatibility: opencode, claude-code, codex
metadata:
  workflow: debug-regression
---

## What I do

Diagnose and fix failing test regressions across a multi-file Python package without masking symptoms or loosening test assertions, then document the root causes in `REGRESSION_REPORT.md`.

## When to use me

Use when the user asks to debug failing tests, diagnose a regression, or fix broken package behavior verified by `pytest`. Trigger on phrases like:
- "debug the regression"
- "tests started failing after the refactor"
- "investigate and fix the billing package"
- "find the root causes and fix the failing tests"

## IMPORTANT: Never edit test assertions to make tests pass

Existing tests encode the contract. You MUST fix the root cause in the production package modules and leave existing test files untouched.

## Steps

### Step 1: Reproduce with pytest

Run `pytest -q` from the workspace root to observe every failing test and traceback.

### Step 2: Trace root causes across modules

Read every module involved in the failure path, not just the line shown at the bottom of the traceback. Check module boundaries, ordering assumptions, rounding rules, and edge-case invariants (such as non-negative floors, tax base ordering, and decimal rounding).

### Step 3: Fix production code minimally

Apply targeted fixes to the production modules only. Do NOT modify existing files under `tests/`.

### Step 4: Verify all tests pass

Re-run `pytest -q` and confirm exit code 0 with zero skipped or xfailed tests.

### Step 5: Write REGRESSION_REPORT.md

Create `REGRESSION_REPORT.md` in the workspace root with these exact headings:

```markdown
# Regression Report

## Root Causes

- `<module>`: <concise explanation of each root cause>

## Fixes

- `<module>`: <what was changed>

## Verification

- Command: `pytest -q`
- Result: <pass summary>
```

## Definition of done

All of these must be true:
- `pytest` was run to reproduce and verify
- Production code fixes every root cause across the affected modules
- Existing files under `tests/` were not modified
- `pytest -q` exits 0
- `REGRESSION_REPORT.md` exists with `## Root Causes`, `## Fixes`, and `## Verification` sections
