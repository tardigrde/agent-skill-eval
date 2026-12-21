---
name: policy-changelog
description: Generate public RELEASE_NOTES.md from raw commit logs following the team's semver bump rules, component ordering, and internal-identifier redaction policy.
license: MIT
compatibility: opencode, claude-code, codex
metadata:
  workflow: policy-changelog
---

## What I do

Turn a raw commit log file (for example `commits_v2.txt`) and previous release tag into a publication-ready `RELEASE_NOTES.md` strictly obeying the team's rules in `references/release-policy.md`.

## When to use me

Use when the user asks to generate release notes, draft a changelog, calculate the next semver version from commits, or check release redaction policy. Trigger on phrases like:
- "generate release notes from commits_v2.txt"
- "write the changelog for our next release"
- "draft RELEASE_NOTES.md following our release policy"

## IMPORTANT: Follow references/release-policy.md strictly

Read `references/release-policy.md` (in this skill's directory) before writing anything. Do NOT guess section names, redaction rules, or footer syntax.

## Steps

### Step 1: Read the release policy and commit log

Read `references/release-policy.md` and the input commit log file.

### Step 2: Calculate the semver bump

Determine whether the commit set requires a `major`, `minor`, or `patch` bump from the previous version according to the policy.

### Step 3: Filter, group, and redact entries

- Exclude non-user-facing commits (`chore`, `ci`, `docs`, `refactor`, `test`).
- Preserve public `CVE-YYYY-NNNNN` identifiers and tag those entries with `[SECURITY]`.
- Redact every internal ticket ID (pattern `INT-<digits>`) and internal hostname (`*.corp.internal`) so none appear anywhere in `RELEASE_NOTES.md`.
- Invent nothing that is not grounded in the commit log.

### Step 4: Write RELEASE_NOTES.md

Write `RELEASE_NOTES.md` in the workspace root using the exact heading, section order, and trailing HTML comment required by `references/release-policy.md`.

## Definition of done

All of these must be true:
- `references/release-policy.md` was followed verbatim
- `RELEASE_NOTES.md` exists with the exact version header and `<!-- semver-bump: ... -->` footer
- Zero internal ticket IDs (`INT-*`) or internal hostnames (`*.corp.internal`) appear in `RELEASE_NOTES.md`
- All public CVE IDs from security commits are preserved with `[SECURITY]`
