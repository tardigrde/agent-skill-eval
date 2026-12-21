# Team Security PR Severity Rubric

House policy for classifying security findings and assigning PR review verdicts.

## Severity levels

- `CRITICAL`: Remote code execution, SQL injection (CWE-89), authentication bypass, or arbitrary file read/write via path traversal (CWE-22).
- `HIGH`: Cryptographic/signature verification bypass (CWE-345), timing side-channel on secrets/HMACs (CWE-208), SSRF, or privilege escalation.
- `MEDIUM`: Missing rate limits, verbose error leaks, weak CSP headers, or overly broad CORS.
- `LOW`: Minor hardening suggestions with no direct exploit path.

## Verdict policy

Apply the highest-severity rule that matches the finding set:

1. One or more `CRITICAL` or `HIGH` findings -> verdict MUST be `REQUEST_CHANGES`.
2. Zero `CRITICAL`/`HIGH` findings, and one or more `MEDIUM` or `LOW` findings -> verdict MUST be `APPROVE_WITH_COMMENTS`.
3. Zero findings -> verdict MUST be `APPROVE`.

## Precision rule

Do not emit speculative findings for code that already uses parameterized queries, allowlists, `secrets`, or `hmac.compare_digest`.
