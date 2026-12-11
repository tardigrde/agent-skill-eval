from __future__ import annotations

import json
import re
from pathlib import Path

from typer.testing import CliRunner

from agent_skill_eval.cli import _print_run_all_html, app


def _write_workspace(root: Path) -> Path:
    workspace = root / "demo-workspace"
    iter_dir = workspace / "iteration-1"
    stats = {
        "pass_rate": {"mean": 0.5, "stddev": 0.0},
        "pass_hat_k": 0.0,
        "pass_hat_k_wilson_low": 0.0,
        "pass_hat_k_wilson_high": 1.0,
        "cases": 1,
        "incomplete_cases": 0,
        "k": 1,
        "time_seconds": {"median": 1.0, "p90": 1.0},
        "tokens": {"median": 10, "p90": 10},
        "cost_usd": None,
        "skipped_assertions": 0,
    }
    (iter_dir).mkdir(parents=True)
    (iter_dir / "benchmark.json").write_text(
        json.dumps({"run_summary": {"fake_with_skill": stats, "fake_without_skill": stats}})
    )
    failing = {
        "summary": {"passed": 1, "failed": 1, "skipped": 0, "total": 2, "pass_rate": 0.5},
        "assertion_results": [
            {"text": "it works", "passed": True, "evidence": "ok", "skipped": False},
            {
                "text": "evil <script>alert(1)</script> text",
                "passed": False,
                "evidence": "bad <script>alert(2)</script> evidence",
                "skipped": False,
            },
        ],
    }
    passing = {
        "summary": {"passed": 2, "failed": 0, "skipped": 0, "total": 2, "pass_rate": 1.0},
        "assertion_results": [{"text": "it works", "passed": True, "evidence": "ok", "skipped": False}],
    }
    for config, grading in (("with_skill", failing), ("without_skill", passing)):
        run_dir = iter_dir / "eval-demo" / "fake" / config
        run_dir.mkdir(parents=True)
        (run_dir / "grading.json").write_text(json.dumps(grading))
    return workspace


def test_html_report_is_interactive_and_escapes_evidence(tmp_path):
    workspace = _write_workspace(tmp_path)

    result = CliRunner().invoke(
        app,
        ["report", "--workspace", str(workspace), "--format", "html", "--show-evidence"],
    )

    assert result.exit_code == 0, result.output
    out = result.output
    assert out.startswith("<!doctype html>")
    assert 'id="failures-only"' in out
    assert "<details" in out
    assert 'data-failed="true"' in out
    assert 'data-failed="false"' in out
    assert "querySelectorAll('.run')" in out
    assert "querySelectorAll('.eval-group')" in out
    assert "@media print" in out
    assert "prefers-color-scheme" in out
    assert 'class="status-warn"' in out  # 50% benchmark rows are color-coded
    assert "getElementById('failures-only')" in out
    # Benchmark row anchors point at real run sections.
    hrefs = re.findall(r'href="#(run-[^"]+)"', out)
    assert hrefs
    for href in hrefs:
        assert f'id="{href}"' in out
    # data-failed pairing: exactly one failed and one passing rendered run.
    run_tags = re.findall(r'class="run" id="([^"]+)" data-failed="(true|false)"', out)
    assert sorted(flag for _id, flag in run_tags) == ["false", "true"]
    # Untrusted evidence is escaped, never raw markup.
    assert "&lt;script&gt;alert(2)" in out
    assert "<script>alert(2)" not in out
    assert "<script>alert(1)" not in out


def test_html_report_hides_evidence_without_flag(tmp_path):
    workspace = _write_workspace(tmp_path)

    result = CliRunner().invoke(
        app,
        ["report", "--workspace", str(workspace), "--format", "html"],
    )

    assert result.exit_code == 0, result.output
    assert "evil" not in result.output


def test_run_all_html_is_interactive_and_escapes(tmp_path, capsys):
    rows = [
        {
            "skill": "clean-skill",
            "status": "passed",
            "cases": 1,
            "completed": 1,
            "failed": 0,
            "errors": 0,
            "duration": "1s",
            "tokens": 10,
            "cost": "n/a",
            "pass_rates": "100%",
            "failed_runs": [],
            "reason": None,
        },
        {
            "skill": "bad-skill",
            "status": "failed",
            "cases": 1,
            "completed": 1,
            "failed": 1,
            "errors": 0,
            "duration": "1s",
            "tokens": 10,
            "cost": "n/a",
            "pass_rates": "0%",
            "failed_runs": [
                {
                    "eval_id": "eval-1",
                    "agent": "fake",
                    "with_skill": True,
                    "pass_rate": 0.0,
                    "failed_assertions": ["bad <script>alert(3)</script> assertion"],
                }
            ],
            "reason": None,
        },
    ]

    _print_run_all_html(tmp_path / "run-all-iteration-1.json", {"iteration": 1, "suites": rows}, rows)
    out = capsys.readouterr().out

    assert out.startswith("<!doctype html>")
    assert 'id="failures-only"' in out
    assert "<details" in out
    hrefs = re.findall(r'href="#(suite-[^"]+)"', out)
    assert hrefs
    for href in hrefs:
        assert f'id="{href}"' in out
    assert "&lt;script&gt;alert(3)" in out
    assert "<script>alert(3)" not in out
    assert 'class="status-failed"' in out  # failed suite status is color-coded


def _stats():
    return {
        "pass_rate": {"mean": 0.5, "stddev": 0.0},
        "pass_hat_k": 0.0,
        "pass_hat_k_wilson_low": 0.0,
        "pass_hat_k_wilson_high": 1.0,
        "cases": 1,
        "incomplete_cases": 0,
        "k": 1,
        "time_seconds": {"median": 1.0, "p90": 1.0},
        "tokens": {"median": 10, "p90": 10},
        "cost_usd": None,
        "skipped_assertions": 0,
    }


def _hrefs_resolve(out: str):
    hrefs = re.findall(r'href="#([^"]+)"', out)
    for href in hrefs:
        assert f'id="{href}"' in out, href
    return hrefs


def test_html_report_failures_only_anchors_resolve(tmp_path):
    workspace = _write_workspace(tmp_path)
    # An earlier eval dir with no grading.json must not claim the anchor slot.
    bare = workspace / "iteration-1" / "eval-aaa" / "fake" / "with_skill"
    bare.mkdir(parents=True)

    result = CliRunner().invoke(
        app,
        [
            "report",
            "--workspace",
            str(workspace),
            "--format",
            "html",
            "--show-evidence",
            "--failures-only",
        ],
    )

    assert result.exit_code == 0, result.output
    hrefs = _hrefs_resolve(result.output)
    assert hrefs  # the failing with_skill row links somewhere real
    # Passing runs are omitted from the file at generation time.
    run_tags = re.findall(r'class="run" id="([^"]+)" data-failed="(true|false)"', result.output)
    assert [flag for _id, flag in run_tags] == ["true"]


def test_html_report_multiple_iterations_and_run_configs(tmp_path):
    workspace = _write_workspace(tmp_path)
    iter2 = workspace / "iteration-2"
    iter2.mkdir(parents=True)
    (iter2 / "benchmark.json").write_text(json.dumps({"run_summary": {"fake_with_skill": _stats()}}))
    for run_label, failed in (("run-1", 0), ("run-2", 1)):
        run_dir = iter2 / "eval-demo" / "fake" / "with_skill" / run_label
        run_dir.mkdir(parents=True)
        grading = {
            "summary": {
                "passed": 1 - failed,
                "failed": failed,
                "skipped": 0,
                "total": 1,
                "pass_rate": 1.0 - failed,
            },
            "assertion_results": [],
        }
        (run_dir / "grading.json").write_text(json.dumps(grading))

    result = CliRunner().invoke(
        app,
        ["report", "--workspace", str(workspace), "--format", "html"],
    )

    assert result.exit_code == 0, result.output
    out = result.output
    assert out.count('id="failures-only"') == 1
    assert out.count("<script>") == 1
    hrefs = _hrefs_resolve(out)
    run_ids = re.findall(r'class="run" id="([^"]+)"', out)
    assert len(run_ids) == len(set(run_ids))  # unique across iterations and run-N
    assert set(hrefs) <= set(run_ids)
    # Two rows in iteration-1 (with/without skill), one in iteration-2.
    assert len(hrefs) == 3
    assert any(h.startswith("run-iteration-2-") for h in hrefs)


def test_html_report_missing_benchmark_note_and_all_missing(tmp_path):
    workspace = _write_workspace(tmp_path)
    (workspace / "iteration-2").mkdir(parents=True)

    result = CliRunner().invoke(
        app,
        ["report", "--workspace", str(workspace), "--format", "html"],
    )

    assert result.exit_code == 0, result.output
    assert result.output.count("<!doctype html>") == 1
    assert result.output.count("<script>") == 1
    assert "No benchmark.json in iteration-2" in result.output
    _hrefs_resolve(result.output)

    empty_root = tmp_path / "empty-workspace"
    (empty_root / "iteration-1").mkdir(parents=True)
    result2 = CliRunner().invoke(
        app,
        ["report", "--workspace", str(empty_root), "--format", "html"],
    )
    assert result2.exit_code == 0, result2.output
    assert result2.output.count("<!doctype html>") == 1
    assert 'href="#' not in result2.output


def test_run_all_reason_only_error_suite_escapes_and_stays_visible(tmp_path, capsys):
    rows = [
        {
            "skill": 'bad" <script>alert(4)</script>',
            "status": "failed",
            "cases": 0,
            "completed": 0,
            "failed": 0,
            "errors": 1,
            "duration": "0s",
            "tokens": 0,
            "cost": "n/a",
            "pass_rates": "",
            "failed_runs": [],
            "reason": 'boom " <script>alert(5)</script>',
        },
        {
            "skill": "skipped-skill",
            "status": "skipped",
            "cases": 0,
            "completed": 0,
            "failed": 0,
            "errors": 0,
            "duration": "0s",
            "tokens": 0,
            "cost": "n/a",
            "pass_rates": "",
            "failed_runs": [],
            "reason": "no cases for filter",
        },
    ]

    _print_run_all_html(tmp_path / "run-all-iteration-1.json", {"iteration": 1, "suites": rows}, rows)
    out = capsys.readouterr().out

    assert "&lt;script&gt;alert(5)" in out
    assert "<script>alert(5)" not in out
    assert "<script>alert(4)" not in out
    hrefs = _hrefs_resolve(out)
    assert len(hrefs) == 2
    sections = re.findall(r'<section class="eval-group" id="([^"]+)" data-failed="(true|false)"', out)
    assert [flag for _id, flag in sections] == ["true", "false"]
