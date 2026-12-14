# ADR 0002: Grader configuration precedence and key pairing

- **Status:** accepted
- **Date:** 2026-12-14
- **Supersedes:** nothing

## Context

Grader settings (model, base URL, API shape, key) arrive from four places:
CLI flags, environment variables (`RESPONSES_API_*`, `AGENTIC_CHAT_*`,
`OPENAI_BASE_URL`, provider keys), a key file, and artifacts recorded by a
previous run (`evals_meta.json`, reused by `grade`). Two failure modes
recurred:

1. A missing flag was indistinguishable from an explicit default, so an
   env var could silently override an explicit `--grader-model
   <default>`, and `--grader-model ''` (disable LLM grading) had to never
   be overridden.
2. API keys could be sent to the wrong provider: with both
   `OPENROUTER_API_KEY` and `OPENAI_API_KEY` set, the first-present key
   was used for whatever endpoint the client defaulted to.

## Decision

Resolution is centralized in `cli._grader_settings` (writing
`docs/grading.md` as the operator-facing description) and
`graders.resolve_grader_api` / `_grader_api_key_env_names` /
`_effective_grader_base_url` (library paths):

- **Absent vs explicit vs empty is a tri-state.** Typer's `None` default
  means "flag absent". A string flag (including `''`) is explicit and
  always wins over the environment; `''` disables LLM grading.
- **Env model/base only fill gaps, in responses mode only:**
  `RESPONSES_API_*` first, then `AGENTIC_CHAT_*`, per variable.
- **API shape precedence:** explicit `--grader-api`, then base-URL
  suffix, then `RESPONSES_API_BASE_URL` set, then `AGENTIC_CHAT_BASE_URL`
  suffix, then `OPENAI_BASE_URL` suffix, then chat-completions. `grade`
  with no flag reuses the shape recorded in the artifact.
- **Keys are paired to the endpoint family, by exact hostname:**
  responses-vendor bases (`RESPONSES_API_*`/`AGENTIC_CHAT_*` env bases
  or `api.meta.ai`) take only `RESPONSES_API_API_KEY` /
  `AGENTIC_CHAT_API_KEY`; `openrouter.ai` (including the default
  endpoint when no base is configured) takes only
  `OPENROUTER_API_KEY`; `api.openai.com` takes only `OPENAI_API_KEY`.
  Every other operator-chosen base keeps first-present generic order.
  Hostname comparison normalizes case and a trailing dot; substring or
  suffix matching on the raw URL is never used.
- **Credential-bearing base URLs must be https or loopback**, with
  `--allow-insecure-base-url` as the explicit opt-out.
- A key file (`--grader-key-file`) bypasses env pairing entirely; it is
  the operator naming the exact credential for the chosen endpoint.

## Consequences

- One provider's key can no longer leak to another provider's endpoint
  through the default configuration.
- Users who relied on `OPENAI_API_KEY` alone against the default
  OpenRouter endpoint must set `OPENROUTER_API_KEY` (or pass
  `--grader-base-url https://api.openai.com/v1`).
- Artifact-recorded grader settings (model/base/api) are the effective
  defaults for `grade`; graders recorded before these fields existed
  fall back to chat-completions.
