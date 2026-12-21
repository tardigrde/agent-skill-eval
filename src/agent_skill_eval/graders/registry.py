"""Assertion normalization, classification, path safety, and grading summary helpers."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Optional

try:
    from rich.console import Console
except ImportError:  # pragma: no cover - the verifier image has no rich package

    class Console:  # type: ignore[no-redef]
        """Minimal stderr printer used when rich is not installed."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def print(self, *args: Any, **kwargs: Any) -> None:
            print(*args, file=sys.stderr)


from agent_skill_eval.models import (
    AssertionResult,
    AssertionSpec,
    GitStateSnapshot,
    GradingSummary,
    StructuredAssertion,
)

console = Console(stderr=True)
_warned_fallback_dirs: set[str] = set()


def _coerce_structured_assertion(assertion: AssertionSpec | dict[str, Any]) -> StructuredAssertion | None:
    if isinstance(assertion, StructuredAssertion):
        return assertion
    if isinstance(assertion, dict):
        return StructuredAssertion(**assertion)
    return None


def assertion_text(assertion: AssertionSpec | dict[str, Any]) -> str:
    structured = _coerce_structured_assertion(assertion)
    if structured is None:
        return str(assertion)
    if structured.text:
        return structured.text
    details = []
    for field in ("path", "contains", "command", "json_path"):
        value = getattr(structured, field)
        if value:
            details.append(f"{field}={value!r}")
    return structured.type if not details else f"{structured.type} ({', '.join(details)})"


def resolve_assertion_id(assertion: AssertionSpec | dict[str, Any], index: int) -> str:
    """Return a stable assertion ID: explicit structured id or positional ``a{index}``."""
    structured = _coerce_structured_assertion(assertion)
    if structured is not None and structured.id:
        return structured.id
    return f"a{index}"


def classify_assertion(assertion: AssertionSpec | dict[str, Any]) -> str:
    """Return the deterministic check an assertion text routes to, or ``"llm"``.

    Mirrors the routing in ``DeterministicGrader._check_assertion`` exactly.
    ``validate`` uses this to show suite authors which assertions will fall
    through to the LLM rubric (nondeterministic, needs an API key) instead of
    that happening silently at run time.
    """
    structured = _coerce_structured_assertion(assertion)
    if structured is not None:
        return f"structured:{structured.type}"

    if not isinstance(assertion, str):
        return "llm"

    assertion_lower = assertion.lower()

    if "branch" in assertion_lower and (
        "created" in assertion_lower or "exists" in assertion_lower or "new" in assertion_lower
    ):
        return "git-branch"

    if "commit" in assertion_lower and (
        "created" in assertion_lower or "exists" in assertion_lower or "new" in assertion_lower
    ):
        return "git-commit"

    if "push" in assertion_lower and (
        "remote" in assertion_lower or "branch" in assertion_lower or "pushed" in assertion_lower
    ):
        return "pushed"

    # Word-boundary match: a bare "pr" substring would also match
    # "prominently", "present", "approach", etc.
    if re.search(r"\bprs?\b|\bpull request", assertion_lower):
        return "pr-created"

    if (
        "file exists" in assertion_lower
        or ("file" in assertion_lower and "exists" in assertion_lower)
        or ("created" in assertion_lower and any(c in assertion_lower for c in [".", "file"]))
    ):
        return "file-exists"

    if "ran" in assertion_lower and (
        "command" in assertion_lower or any(cmd in assertion_lower for cmd in ["npm", "git", "python", "cargo", "go"])
    ):
        return "command-ran"

    if "contains" in assertion_lower or "includes" in assertion_lower:
        # Without a quoted/backticked pattern this is a prose assertion that
        # happens to contain "contains"/"includes"; it goes to the LLM rubric.
        if re.findall(r'"([^"]+)"', assertion) or re.findall(r"`([^`]+)`", assertion):
            return "content-contains"
        return "llm"

    if "valid json" in assertion_lower:
        return "valid-json"

    return "llm"


def _resolve_workspace_path(output_dir: Path, workspace: Path | None) -> Path:
    """Resolve the agent workspace used for file-based checks.

    Prefers the explicitly passed workspace. Falls back to guessing from the
    output directory layout, which is unreliable (e.g. when re-grading after
    the per-eval workspace was deleted) — so the fallback warns instead of
    happening silently.
    """
    if workspace is not None and workspace.exists():
        return workspace
    if "with_skill" in str(output_dir) or "without_skill" in str(output_dir):
        guess = output_dir.parent.parent
    else:
        guess = output_dir.parent
    key = str(output_dir)
    if key not in _warned_fallback_dirs:
        _warned_fallback_dirs.add(key)
        console.print(
            f"[yellow]Warning: no live workspace for {output_dir}; file-based checks fall back to "
            f"{guess} (saved artifacts only). Results may differ from the original run.[/yellow]"
        )
    return guess


def _normalize_assertion_text(text: str) -> str:
    """Normalize assertion text for matching LLM grader responses.

    LLMs often echo assertions with minor drift (casing, trailing periods,
    collapsed whitespace); without normalization those would be falsely
    treated as missing results and skipped.
    """
    return " ".join(text.lower().split()).rstrip(".")


def _snapshot_evidence_source(method: str) -> str:
    """Evidence source for a snapshot-mode verdict by grading method."""
    if method in {"git-branch", "git-commit", "pushed", "pr-created"}:
        return "git-state"
    if method in {"command-ran"} or method in {
        "structured:command_ran",
        "structured:command_not_ran",
        "structured:tests_pass",
    }:
        return "log"
    return "snapshot"


def _load_state(path: Path) -> Optional[GitStateSnapshot]:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text())
        return GitStateSnapshot(**data)
    except (json.JSONDecodeError, ValueError):
        return None


def summarize_assertion_results(results: list[AssertionResult]) -> GradingSummary:
    """Compute a GradingSummary over assertion results.

    Skipped assertions count toward ``total`` but not toward the pass rate.
    Shared by ``grade_assertions`` and the post-grade hook path, which
    appends hook-produced results and must recompute the summary.
    """
    passed = sum(1 for r in results if r.passed)
    skipped = sum(1 for r in results if r.skipped)
    failed = sum(1 for r in results if not r.passed and not r.skipped)
    total = len(results)
    graded = total - skipped

    return GradingSummary(
        passed=passed,
        failed=failed,
        total=total,
        pass_rate=passed / graded if graded > 0 else 0.0,
        skipped=skipped,
    )
