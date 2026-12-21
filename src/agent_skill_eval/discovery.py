"""Skill and eval-suite discovery helpers shared by CLI and reports."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from agent_skill_eval.skills import SkillInstaller

logger = logging.getLogger(__name__)

DISCOVERY_IGNORED_DIRS = {
    ".git",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".tox",
    ".venv",
    "__pycache__",
    "build",
    "dist",
    "eval-workspace",
    "node_modules",
    "venv",
}


def _eval_suite_listing(root: Path, suites: list[Path]) -> list[dict]:
    rows: list[dict] = []
    seen: set[Path] = set()
    for path in suites:
        if path in seen:
            continue
        seen.add(path)
        rel = str(path.relative_to(root))
        try:
            data = json.loads(path.read_text())
            rows.append(
                {
                    "skill": data.get("skill_name", "?"),
                    "path": rel,
                    "cases": len(data.get("evals", [])),
                    "error": None,
                }
            )
        except (json.JSONDecodeError, OSError) as e:
            rows.append({"skill": "(unparseable)", "path": rel, "cases": None, "error": str(e)})
    return rows


def _skill_eval_pairs(root: Path, suites: list[Path], skills: list[Path]) -> list[dict]:
    rows = [_skill_eval_pair(root, suite) for suite in suites]
    skills_by_name: dict[str, list[Path]] = {}
    for skill in skills:
        skill_dir = skill.parent
        names = {skill_dir.name}
        try:
            names.add(SkillInstaller(skill_dir).frontmatter_name())
        except (OSError, ValueError) as exc:
            logger.debug("Skipping frontmatter name for %s: %s", skill_dir, exc)
        for name in names:
            skills_by_name.setdefault(name, []).append(skill)
    claimed_skill_dirs: set[Path] = set()
    for row in rows:
        if row["status"] == "paired":
            continue
        candidates = skills_by_name.get(str(row.get("skill")), [])
        if len(candidates) == 1:
            matched = candidates[0].parent
            claimed_skill_dirs.add(matched.resolve())
            row["status"] = "paired"
            row["skill_dir"] = str(matched.relative_to(root))
            row["problems"] = [
                p
                for p in row.get("problems", [])
                if "Missing SKILL.md" not in p and "does not match skill directory" not in p
            ]
        elif len(candidates) > 1:
            candidate_names = ", ".join(str(c.parent.relative_to(root)) for c in candidates)
            claimed_skill_dirs.update(c.parent.resolve() for c in candidates)
            row["problems"] = [
                *row.get("problems", []),
                f"Ambiguous skill_name {row.get('skill')!r}: multiple skills match ({candidate_names})",
            ]
            row["status"] = "problem"
    suite_dirs = {suite.parent.parent.resolve() for suite in suites}
    suite_dirs.update((root / row["skill_dir"]).resolve() for row in rows if row["status"] == "paired")
    suite_dirs.update(claimed_skill_dirs)
    for skill in skills:
        skill_dir = skill.parent.resolve()
        if skill_dir not in suite_dirs:
            rel = str(skill.parent.relative_to(root))
            rows.append(
                {
                    "status": "missing-evals",
                    "skill": skill.parent.name,
                    "skill_dir": rel,
                    "evals_path": None,
                    "problems": ["No evals/evals.json found next to this skill"],
                }
            )
    return rows


def _skill_eval_pair(root: Path, suite: Path, skill_name: str | None = None) -> dict:
    skill_dir = suite.parent.parent
    skill_md = skill_dir / "SKILL.md"
    rel_skill_dir = str(skill_dir.relative_to(root))
    rel_suite = str(suite.relative_to(root))
    problems: list[str] = []

    if skill_name is None:
        try:
            data = json.loads(suite.read_text())
            raw_skill_name = data.get("skill_name")
            skill_name = str(raw_skill_name) if raw_skill_name else None
        except (json.JSONDecodeError, OSError):
            skill_name = None

    plugin_style = skill_dir.parent.name == "skills"
    if not skill_md.exists():
        if plugin_style:
            problems.append("Missing SKILL.md next to plugin-style eval suite")
        return {
            "status": "problem" if problems else "external-suite",
            "skill": skill_name,
            "skill_dir": rel_skill_dir,
            "evals_path": rel_suite,
            "problems": problems,
        }

    problems.extend(SkillInstaller(skill_dir).frontmatter_problems())
    if skill_name and skill_name != skill_dir.name:
        problems.append(f"eval suite skill_name {skill_name!r} does not match skill directory {skill_dir.name!r}")

    return {
        "status": "problem" if problems else "paired",
        "skill": skill_name or skill_dir.name,
        "skill_dir": rel_skill_dir,
        "evals_path": rel_suite,
        "problems": problems,
    }


def _discover_eval_suites(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return sorted(
        path for path in root.rglob("evals.json") if path.parent.name == "evals" and not _is_discovery_ignored(path)
    )


def _discover_skills(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return sorted(path for path in root.rglob("SKILL.md") if not _is_discovery_ignored(path))


def _is_discovery_ignored(path: Path) -> bool:
    return any(part in DISCOVERY_IGNORED_DIRS for part in path.parts)
