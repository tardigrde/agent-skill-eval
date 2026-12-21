from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from agent_skill_eval.fixtures import fixture_target_collisions, unsafe_fixture_path_reason
from agent_skill_eval.graders import assertion_text, classify_assertion
from agent_skill_eval.models import EvalSuite, StructuredAssertion


class EvalSuiteValidationError(ValueError):
    """Raised when an eval suite is structurally invalid."""


@dataclass(frozen=True)
class AssertionClassification:
    eval_id: str
    assertion: str
    method: str


@dataclass(frozen=True)
class EvalSuiteValidationReport:
    evals_path: Path
    skill_name: str
    selected_eval_count: int
    selected_by_eval_id: bool
    total_assertions: int
    side_effect_counts: dict[str, int]
    selected_side_effect_levels: tuple[str, ...]
    assertion_classifications: tuple[AssertionClassification, ...]
    strict_warnings: tuple[str, ...] = ()

    @property
    def llm_assertions(self) -> tuple[AssertionClassification, ...]:
        return tuple(a for a in self.assertion_classifications if a.method == "llm")

    @property
    def deterministic_assertions(self) -> tuple[AssertionClassification, ...]:
        return tuple(a for a in self.assertion_classifications if a.method != "llm")


def load_and_validate_suite(
    evals_path: Path,
    eval_ids: list[str] | None = None,
    side_effect_levels: list[str] | None = None,
    skill_text: str | None = None,
) -> tuple[EvalSuite, EvalSuiteValidationReport]:
    """Load an eval suite and apply all pre-run validation checks.

    This is intentionally shared by ``validate`` and ``run`` so a suite that
    passes the cheap validation command cannot later fail differently, or
    worse, silently skip missing fixtures during a live agent run.
    """

    if not evals_path.exists():
        raise EvalSuiteValidationError(f"File not found: {evals_path}")

    try:
        data = json.loads(evals_path.read_text())
    except json.JSONDecodeError as e:
        raise EvalSuiteValidationError(f"Invalid JSON: {e}") from e

    try:
        full_suite = EvalSuite(**data)
    except Exception as e:
        raise EvalSuiteValidationError(f"Schema validation failed:\n{e}") from e

    ids = [str(e.id) for e in full_suite.evals]
    duplicates = sorted({eval_id for eval_id in ids if ids.count(eval_id) > 1})
    if duplicates:
        raise EvalSuiteValidationError(f"Duplicate eval ids: {duplicates}")

    def _unsafe_identifier(value: str) -> bool:
        return not value or "/" in value or "\\" in value or ".." in Path(value).parts or Path(value).is_absolute()

    if _unsafe_identifier(full_suite.skill_name):
        raise EvalSuiteValidationError(
            f"Invalid skill_name {full_suite.skill_name!r}: must not contain path separators or '..'"
        )
    bad_ids = [eval_id for eval_id in ids if _unsafe_identifier(eval_id)]
    if bad_ids:
        raise EvalSuiteValidationError(f"Invalid eval id(s) {bad_ids}: must not contain path separators or '..'")

    try:
        suite = full_suite.filtered_by_ids(eval_ids)
    except ValueError as e:
        raise EvalSuiteValidationError(str(e)) from e

    try:
        suite = suite.filtered_by_side_effect_levels(side_effect_levels)
    except ValueError as e:
        raise EvalSuiteValidationError(str(e)) from e
    if side_effect_levels and not suite.evals:
        raise EvalSuiteValidationError(
            "No evals matched side-effect level filter. Requested: " + ", ".join(side_effect_levels)
        )

    fixture_errors = []
    missing_files = []
    prompt_errors = []
    stage_errors = []
    skill_invoke_re = re.compile(
        rf"(?:\${re.escape(suite.skill_name)}\b|/{re.escape(suite.skill_name)}\b|"
        rf"\buse\s+the\s+\$?{re.escape(suite.skill_name)}\s+skill\b)",
        re.IGNORECASE,
    )
    for eval_case in suite.evals:
        if eval_case.force_skill_invocation and skill_invoke_re.search(eval_case.prompt):
            prompt_errors.append(
                f"eval '{eval_case.id}': force_skill_invocation=true already prepends the skill "
                f"invocation for the with_skill arm; remove the explicit '{suite.skill_name}' "
                "invocation from prompt so the without_skill baseline is not contaminated."
            )
        if eval_case.stage_files and not eval_case.uncommitted_files:
            stage_errors.append(
                f"eval '{eval_case.id}': stage_files=true requires uncommitted_files to stage "
                "(committed files are already tracked in the baseline commit)."
            )
        # files, uncommitted_files, and verifier_files are validated the same
        # way. A target shared across files and uncommitted_files is allowed
        # on purpose (the uncommitted copy overwrites the committed baseline
        # file); collisions within any single list are errors.
        for file_paths in (eval_case.files, eval_case.uncommitted_files, eval_case.verifier_files):
            for file_path in file_paths:
                reason = unsafe_fixture_path_reason(file_path)
                if reason:
                    fixture_errors.append(f"eval '{eval_case.id}': {file_path}: {reason}")
            collisions = fixture_target_collisions(file_paths)
            for target, sources in collisions.items():
                fixture_errors.append(
                    f"eval '{eval_case.id}': workspace fixture target {target!r} is used by: " + ", ".join(sources)
                )
            for file_path in file_paths:
                if not (evals_path.parent / file_path).exists():
                    missing_files.append(f"eval '{eval_case.id}': {file_path}")
    if prompt_errors:
        raise EvalSuiteValidationError(
            "Prompt contamination problems:\n" + "\n".join(f"  - {m}" for m in prompt_errors)
        )
    if stage_errors:
        raise EvalSuiteValidationError(
            "Staging configuration problems:\n" + "\n".join(f"  - {m}" for m in stage_errors)
        )
    if fixture_errors:
        raise EvalSuiteValidationError("Fixture path problems:\n" + "\n".join(f"  - {m}" for m in fixture_errors))
    if missing_files:
        raise EvalSuiteValidationError(
            "Referenced fixture files not found:\n" + "\n".join(f"  - {m}" for m in missing_files)
        )

    structured_errors = _structured_assertion_errors(suite)
    if structured_errors:
        raise EvalSuiteValidationError(
            "Structured assertion problems:\n" + "\n".join(f"  - {m}" for m in structured_errors)
        )

    classifications: list[AssertionClassification] = []
    total_assertions = 0
    side_effect_counts: dict[str, int] = {}
    for eval_case in suite.evals:
        side_effect_counts[eval_case.side_effect_level] = side_effect_counts.get(eval_case.side_effect_level, 0) + 1
        for assertion in eval_case.assertions:
            total_assertions += 1
            classifications.append(
                AssertionClassification(
                    eval_id=str(eval_case.id),
                    assertion=assertion_text(assertion),
                    method=classify_assertion(assertion),
                )
            )

    report = EvalSuiteValidationReport(
        evals_path=evals_path,
        skill_name=suite.skill_name,
        selected_eval_count=len(suite.evals),
        selected_by_eval_id=bool(eval_ids),
        total_assertions=total_assertions,
        side_effect_counts=side_effect_counts,
        selected_side_effect_levels=tuple(side_effect_levels or []),
        assertion_classifications=tuple(classifications),
        strict_warnings=tuple(_strict_warnings(suite, classifications, skill_text=skill_text)),
    )
    return suite, report


def _structured_assertion_errors(suite: EvalSuite) -> list[str]:
    errors: list[str] = []
    for eval_case in suite.evals:
        seen_ids: set[str] = set()
        for index, assertion in enumerate(eval_case.assertions, start=1):
            if not isinstance(assertion, StructuredAssertion):
                continue
            prefix = f"eval '{eval_case.id}' assertion {index} ({assertion.type})"
            if assertion.id is not None:
                if not assertion.id.strip():
                    errors.append(f"{prefix}: id must be non-empty when set")
                elif assertion.id in seen_ids:
                    errors.append(f"{prefix}: duplicate assertion id {assertion.id!r}")
                else:
                    seen_ids.add(assertion.id)
            for field in _required_structured_fields(assertion):
                value = getattr(assertion, field)
                if value is None or value == "":
                    errors.append(f"{prefix}: missing required field '{field}'")
            if assertion.path:
                path = Path(assertion.path)
                if path.is_absolute() or ".." in path.parts:
                    errors.append(f"{prefix}: path must be relative and stay inside the workspace")
            if assertion.cwd:
                cwd_path = Path(assertion.cwd)
                if cwd_path.is_absolute() or ".." in cwd_path.parts:
                    errors.append(f"{prefix}: cwd must be relative and stay inside the workspace")
            if assertion.timeout is not None and assertion.timeout <= 0:
                errors.append(f"{prefix}: timeout must be positive")
    return errors


def _required_structured_fields(assertion: StructuredAssertion) -> tuple[str, ...]:
    if assertion.type in {"file_exists", "file_not_exists", "file_unchanged"}:
        return ("path",)
    if assertion.type in {"file_contains", "file_not_contains"}:
        return ("contains",)
    if assertion.type in {"command_ran", "command_not_ran", "command_passes"}:
        return ("command",)
    if assertion.type in {"json_path", "json_path_not_exists"}:
        return ("json_path",)
    return ()


_NORMATIVE_RE = re.compile(r"\b(must|never|always|required|requires|do not|don't|only|whenever)\b", re.IGNORECASE)
_RULE_STOPWORDS = {
    "must",
    "never",
    "always",
    "required",
    "requires",
    "when",
    "whenever",
    "that",
    "this",
    "with",
    "from",
    "only",
    "without",
    "your",
    "then",
    "into",
    "over",
    "under",
    "each",
    "every",
    "make",
    "sure",
}


def _rule_tokens(text: str) -> set[str]:
    """Content tokens (len>=4, lightly singularized) for rule matching."""
    tokens = set()
    for word in re.findall(r"[a-z0-9_]{4,}", text.lower()):
        if word in _RULE_STOPWORDS:
            continue
        if word.endswith("ies") and len(word) > 4:
            word = word[:-3] + "y"
        elif word.endswith("es") and len(word) > 4:
            word = word[:-2]
        elif word.endswith("s") and len(word) > 4:
            word = word[:-1]
        tokens.add(word)
    return tokens


def _rule_units(skill_text: str) -> list[str]:
    """Logical rule lines: frontmatter/fences skipped, wrapped lines joined."""
    units: list[str] = []
    buffer = ""
    in_frontmatter = skill_text.startswith("---")
    in_fence = False
    for index, raw_line in enumerate(skill_text.splitlines()):
        stripped = raw_line.strip()
        if index == 0 and in_frontmatter:
            continue
        if in_frontmatter:
            if stripped.startswith("---"):
                in_frontmatter = False
            continue
        if stripped.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        if stripped.startswith("#"):
            if buffer:
                units.append(buffer)
                buffer = ""
            continue
        line = stripped.lstrip(">-* ").strip()
        if not line:
            if buffer:
                units.append(buffer)
                buffer = ""
            continue
        buffer = f"{buffer} {line}".strip()
        if buffer.endswith(":"):
            buffer = ""
            continue
        if buffer.endswith((".", ";")):
            units.append(buffer)
            buffer = ""
    if buffer:
        units.append(buffer)
    return units


def skill_rule_gap_warnings(skill_text: str, suite: EvalSuite) -> list[str]:
    """Heuristic audit: normative SKILL.md rules with no matching assertion.

    A rule unit (containing must/never/always/…) counts as covered when any
    assertion text shares at least two of its content tokens (whole-word,
    lightly singularized). This is a low-signal smoke check, not proof of
    coverage — hence a single summary warning rather than per-rule errors.
    """
    assertion_token_sets = [_rule_tokens(assertion_text(a)) for case in suite.evals for a in case.assertions]
    if not assertion_token_sets:
        return []
    gaps = 0
    for line in _rule_units(skill_text):
        if len(line) < 20 or not _NORMATIVE_RE.search(line):
            continue
        keywords = _rule_tokens(line)
        if len(keywords) < 2:
            continue
        if not any(len(keywords & tokens) >= 2 for tokens in assertion_token_sets):
            gaps += 1
    if gaps:
        return [
            f"{gaps} normative SKILL.md rule(s) have no matching assertion (heuristic keyword check); "
            "consider a case per rule"
        ]
    return []


def _strict_warnings(
    suite: EvalSuite, classifications: list[AssertionClassification], skill_text: str | None = None
) -> list[str]:
    warnings: list[str] = []
    if not suite.evals:
        warnings.append("suite has no selected eval cases")
        return warnings

    if not classifications:
        warnings.append("suite has no assertions")
    elif all(item.method == "llm" for item in classifications):
        warnings.append("all assertions require LLM grading; add deterministic assertions for CI-grade signal")
    elif sum(1 for item in classifications if item.method == "llm") / len(classifications) >= 0.8:
        llm_share = sum(1 for item in classifications if item.method == "llm") / len(classifications)
        warnings.append(f"most assertions ({llm_share:.0%}) require LLM grading; deterministic signal is thin")

    if not any("skill_effect" in eval_case.tags for eval_case in suite.evals):
        warnings.append(
            'suite has no skill_effect-tagged case; tag cases that measure skill effect with "skill_effect"'
        )

    # Same assertion set under a different prompt/trigger mode is the
    # canonical trigger-variation design, not duplication: signature
    # includes prompt and trigger mode so only true repeats warn.
    signatures: dict[tuple, int] = {}
    for eval_case in suite.evals:
        texts = tuple(sorted(assertion_text(a).strip().lower() for a in eval_case.assertions))
        if texts:
            signature = (texts, eval_case.prompt, eval_case.force_skill_invocation, eval_case.should_trigger)
            signatures[signature] = signatures.get(signature, 0) + 1
    duplicated = sum(1 for count in signatures.values() if count > 1)
    if duplicated:
        warnings.append(
            f"{duplicated} duplicated assertion set(s) across cases; cases will not measure different things"
        )

    if all(eval_case.force_skill_invocation for eval_case in suite.evals):
        warnings.append("all evals force skill invocation; add at least one natural trigger case")
    if not any(eval_case.should_trigger and not eval_case.force_skill_invocation for eval_case in suite.evals):
        warnings.append("suite has no natural trigger case")
    if not _has_negative_control(suite):
        warnings.append("suite has no negative or missing-input control case")

    levels = {eval_case.side_effect_level for eval_case in suite.evals}
    if not (levels & {"static", "local-only"}):
        warnings.append("suite has no static or local-only eval; add a cheap pre-flight case")
    if skill_text:
        warnings.extend(skill_rule_gap_warnings(skill_text, suite))
    return warnings


def _has_negative_control(suite: EvalSuite) -> bool:
    negative_types = {"file_not_exists", "file_not_contains", "command_not_ran", "json_path_not_exists"}
    negative_id_words = (
        "missing",
        "negative",
        "invalid",
        "without",
        "should-not",
        "does-not",
        "no-",
        "stop",
    )
    negative_text = ("does not", "do not", "must not", "should not", "not execute", "not write", "missing")
    for eval_case in suite.evals:
        eval_id = str(eval_case.id).lower()
        if not eval_case.should_trigger:
            return True
        if any(word in eval_id for word in negative_id_words):
            return True
        for assertion in eval_case.assertions:
            if isinstance(assertion, StructuredAssertion) and assertion.type in negative_types:
                return True
            text = assertion_text(assertion).lower()
            if any(phrase in text for phrase in negative_text):
                return True
    return False
