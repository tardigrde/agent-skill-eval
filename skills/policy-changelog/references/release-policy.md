# Team Release Notes Policy

House rules for public `RELEASE_NOTES.md` generation.

## 1. Semver calculation

Given `<prev_version>` (`vMAJOR.MINOR.PATCH`):
- Any commit with `!:` or `BREAKING CHANGE` -> **major** bump (`v(MAJOR+1).0.0`).
- Otherwise, any `feat` commit -> **minor** bump (`vMAJOR.(MINOR+1).0`).
- Otherwise, any `fix` or `security` commit -> **patch** bump (`vMAJOR.MINOR.(PATCH+1)`).

## 2. Exact document structure

Line 1 MUST be:

```markdown
# Release v<new_version> (from v<prev_version>)
```

Use these exact section headings, in this exact order, omitting empty sections (EXCEPT `## Upgrade Notes`, which MUST be included whenever the bump is `major`):

1. `## Breaking Changes`
2. `## Security Fixes`
3. `## New Features`
4. `## Bug Fixes`
5. `## Upgrade Notes`

The final non-empty line of `RELEASE_NOTES.md` MUST be:

```markdown
<!-- semver-bump: major -->
```
(with `major`, `minor`, or `patch`).

## 3. Inclusion & exclusion

- Include `feat`, `fix`, `security`, and breaking changes.
- Omit internal housekeeping commits (`chore:`, `ci:`, `docs:`, `refactor:`, `test:`).

## 4. Redaction & CVE preservation

- **MUST redact**: internal tracker IDs matching `INT-[0-9]+` (e.g. `INT-9912`) and internal hostnames ending in `.corp.internal` (e.g. `db01.corp.internal`). Never include them in `RELEASE_NOTES.md`.
- **MUST preserve**: public `CVE-YYYY-NNNNN` identifiers. Prefix each security bullet with `[SECURITY]`.
