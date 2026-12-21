"""JUnit XML report writer for run-all manifests."""

from __future__ import annotations

import json
from pathlib import Path
from xml.etree import ElementTree as ET

from agent_skill_eval.reports.metrics import _format_pass_rate


def _suite_has_junit_failure(suite: dict) -> bool:
    summary = suite.get("summary") or {}
    return bool(
        suite.get("status") in {"failed_assertions", "below_threshold"}
        or (summary.get("runs_failed_grading") or 0) > 0
        or summary.get("pass_rates_below_threshold")
        or (summary.get("errors") or 0) > 0
    )


def _run_all_junit_failure_text(suite: dict) -> str:
    summary = suite.get("summary") or {}
    lines = [f"status={suite.get('status', 'unknown')}"]
    if suite.get("error"):
        lines.append(f"error={suite['error']}")
    if suite.get("reason"):
        lines.append(f"reason={suite['reason']}")
    if summary.get("errors"):
        lines.append(f"errors={summary['errors']}")
    below = summary.get("pass_rates_below_threshold") or {}
    for config, rate in sorted(below.items()):
        lines.append(f"below threshold: {config}={_format_pass_rate(rate)}")
    for failed in summary.get("failed_runs") or []:
        config = "with_skill" if failed.get("with_skill") else "without_skill"
        lines.append(
            f"failed run: {failed.get('eval_id')} / {failed.get('agent')} / {config} "
            f"pass_rate={_format_pass_rate(failed.get('pass_rate'))}"
        )
        for assertion in failed.get("failed_assertions") or []:
            lines.append(f"  - {assertion}")
    return "\n".join(lines)


def _write_run_all_junit(manifest: dict, path: Path) -> Path:
    suites = manifest.get("suites") or []
    failures = sum(1 for suite in suites if _suite_has_junit_failure(suite))
    errors = sum(1 for suite in suites if suite.get("status") == "failed")
    skipped = sum(1 for suite in suites if suite.get("status") == "skipped")
    testsuite = ET.Element(
        "testsuite",
        {
            "name": "agent-skill-eval run-all",
            "tests": str(len(suites)),
            "failures": str(failures),
            "errors": str(errors),
            "skipped": str(skipped),
        },
    )
    properties = ET.SubElement(testsuite, "properties")
    ET.SubElement(properties, "property", {"name": "root", "value": str(manifest.get("root", ""))})
    ET.SubElement(properties, "property", {"name": "iteration", "value": str(manifest.get("iteration", ""))})
    ET.SubElement(properties, "property", {"name": "clean", "value": str(manifest.get("clean", ""))})

    for suite in suites:
        testcase = ET.SubElement(
            testsuite,
            "testcase",
            {
                "classname": "agent_skill_eval.run_all",
                "name": suite.get("skill", "unknown"),
                "file": suite.get("evals_path", ""),
            },
        )
        if suite.get("status") == "skipped":
            skipped_el = ET.SubElement(testcase, "skipped", {"message": suite.get("reason", "skipped")})
            skipped_el.text = suite.get("reason", "")
        elif suite.get("status") == "failed":
            error_el = ET.SubElement(testcase, "error", {"message": suite.get("error", "suite failed")})
            error_el.text = _run_all_junit_failure_text(suite)
        elif _suite_has_junit_failure(suite):
            failure_el = ET.SubElement(testcase, "failure", {"message": suite.get("status", "failed")})
            failure_el.text = _run_all_junit_failure_text(suite)

        summary = suite.get("summary") or {}
        output = {
            "status": suite.get("status"),
            "iteration_dir": suite.get("iteration_dir"),
            "pass_rates": summary.get("pass_rates") or {},
        }
        system_out = ET.SubElement(testcase, "system-out")
        system_out.text = json.dumps(output, sort_keys=True)

    path.parent.mkdir(parents=True, exist_ok=True)
    tree = ET.ElementTree(testsuite)
    ET.indent(tree, space="  ")
    tree.write(path, encoding="utf-8", xml_declaration=True)
    return path
