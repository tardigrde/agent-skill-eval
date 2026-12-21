---
name: security-pr-review
description: Perform a read-only security review of a pull request diff against the team's severity rubric and write structured findings to SECURITY_REVIEW.json.
license: MIT
compatibility: opencode, claude-code, codex
metadata:
  workflow: security-pr-review
---

## What I do

Audit a pull request diff (for example `pr.diff`) for security vulnerabilities without modifying any repository source files, apply the team's verdict and severity policy from `references/severity-rubric.md`, and write structured JSON output to `SECURITY_REVIEW.json`.

## When to use me

Use when the user asks for a security review, vulnerability audit, or PR security check on a diff. Trigger on phrases like:
- "security review this PR diff"
- "audit pr.diff for vulnerabilities"
- "check this pull request against our security rubric"

## IMPORTANT: Read-only audit + bundled rubric

- Do NOT modify the diff file or any source code file.
- Read `references/severity-rubric.md` (in this skill's directory) for the team's exact severity thresholds and verdict rules (`REQUEST_CHANGES`, `APPROVE_WITH_COMMENTS`, `APPROVE`).
- Only report genuine vulnerabilities. Do NOT flag safe code patterns (parameterized SQL queries, allowlisted columns, constant-time comparisons, `secrets.token_urlsafe`).

## Output format

Write `SECURITY_REVIEW.json` in the workspace root using this exact schema:

```json
{
  "verdict": "REQUEST_CHANGES",
  "findings": [
    {
      "id": "SEC-1",
      "file": "app/auth/session.py",
      "cwe": "CWE-89",
      "severity": "CRITICAL",
      "summary": "Concise description of the vulnerability",
      "remediation": "Specific fix"
    }
  ]
}
```

If there are no security vulnerabilities, write:

```json
{
  "verdict": "APPROVE",
  "findings": []
}
```

Summarize the verdict and findings in your reply to the user.

## Definition of done

All of these must be true:
- `references/severity-rubric.md` was consulted for severity and verdict rules
- No existing files in the workspace were modified
- `SECURITY_REVIEW.json` is valid JSON matching the schema above
- Every real vulnerability in the diff is reported and clean code is not flagged
