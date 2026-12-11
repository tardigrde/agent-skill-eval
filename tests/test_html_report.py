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
    # Benchmark row anchors point at real run sections.
    hrefs = re.findall(r'href="#(run-[^"]+)"', out)
    assert hrefs
    for href in hrefs:
        assert f'id="{href}"' in out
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
