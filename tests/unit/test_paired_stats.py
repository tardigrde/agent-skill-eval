"""Phase 1 acceptance tests (plan.md items 10-14)."""

from __future__ import annotations

import pytest

from agent_skill_eval.cli import _print_html_report, _print_markdown_report, _print_table_report, _run_all_rows
from agent_skill_eval.models import AgentType, EvalCase, EvalSuite
from agent_skill_eval.runner import compute_benchmark
from agent_skill_eval.validation import skill_rule_gap_warnings


def _run(
    eval_id, with_skill, pass_rate, *, run_index=1, should_trigger=True, skill_invoked=None, assertions=None, total=2
):
    passed = round(pass_rate * total)
    results = assertions
    if results is None:
        results = [
            {"text": "a", "passed": i < passed, "evidence": "", "method": "deterministic", "skipped": False}
            for i in range(total)
        ]
    return {
        "eval_id": eval_id,
        "agent": "opencode",
        "with_skill": with_skill,
        "run_index": run_index,
        "should_trigger": should_trigger,
        "skill_invoked": skill_invoked,
        "timing": {"duration_ms": 1000, "total_tokens": 100, "cost_usd": 0.001},
        "grading": {
            "assertion_results": results,
            "summary": {
                "pass_rate": pass_rate,
                "passed": passed,
                "failed": total - passed,
                "skipped": 0,
                "total": total,
            },
        },
    }


def _results():
    out = {}
    # Case A (positive): with 2 runs (1.0, 0.5) vs without 1 run (0.5).
    out["a-w-r1"] = _run("A", True, 1.0)
    out["a-w-r2"] = _run("A", True, 0.5, run_index=2)
    out["a-b-r1"] = _run("A", False, 0.5)
    # Case B (positive, method mix): full with, zero without, plus 1 error with.
    out["b-w-r1"] = _run(
        "B",
        True,
        1.0,
        assertions=[
            {"text": "d", "passed": True, "evidence": "", "method": "deterministic", "skipped": False},
            {"text": "l", "passed": True, "evidence": "", "method": "llm", "skipped": False},
        ],
    )
    out["b-b-r1"] = _run(
        "B",
        False,
        0.0,
        assertions=[
            {"text": "d", "passed": False, "evidence": "", "method": "deterministic", "skipped": False},
            {"text": "l", "passed": False, "evidence": "", "method": "llm", "skipped": False},
        ],
    )
    out["b-w-r2"] = {
        "error": "boom",
        "eval_id": "B",
        "agent": "opencode",
        "with_skill": True,
        "run_index": 2,
        "should_trigger": True,
    }
    # Case C (negative control): both arms pass; skill falsely invoked once with-skill.
    out["c-w-r1"] = _run("C", True, 1.0, should_trigger=False, skill_invoked=True)
    out["c-w-r2"] = _run("C", True, 1.0, run_index=2, should_trigger=False, skill_invoked=False)
    out["c-w-r3"] = _run("C", True, 1.0, run_index=3, should_trigger=False, skill_invoked=None)
    out["c-b-r1"] = _run("C", False, 1.0, should_trigger=False)
    return out


class TestPaired:
    def test_paired_table_and_means(self):
        bench = compute_benchmark(
            _results(),
            [AgentType.OPENCODE],
            True,
            grader_model="muse-ember-1.1",
            backend="native",
            agent_models={AgentType.OPENCODE: "meta/muse-ember-1.1"},
        )
        assert bench.backend == "native"
        assert bench.grader_model == "muse-ember-1.1"
        assert bench.judge_overlap is True

        paired = bench.paired["opencode"]
        cases = {c.eval_id: c for c in paired.cases}
        assert cases["A"].n_with == 2 and cases["A"].n_without == 1
        assert cases["A"].rate_with == pytest.approx(0.75)
        assert cases["A"].delta == pytest.approx(0.25)
        assert cases["B"].errors_with == 1
        assert cases["B"].delta == pytest.approx(1.0)
        assert cases["C"].delta == pytest.approx(0.0)

        # Wins/losses/ties cover positive cases only (negative case C tie excluded).
        assert (paired.wins, paired.losses, paired.ties) == (2, 0, 0)
        # Equal-case-weight positive mean: (0.25 + 1.0) / 2.
        assert paired.mean_case_delta == pytest.approx(0.625)
        # Errors-as-fail over the same positive case set: case B with-rate
        # becomes 1.0 / (1 run + 1 error) = 0.5, so (0.25 + 0.5) / 2.
        assert paired.errors_as_fail_mean_case_delta == pytest.approx(0.375)

        positive = paired.by_trigger_class["positive"]
        negative = paired.by_trigger_class["negative_control"]
        assert positive["cases"] == 2
        assert positive["mean_case_delta"] == pytest.approx(0.625)
        assert negative["cases"] == 1
        assert negative["mean_case_delta"] == pytest.approx(0.0)

        assert paired.by_method["llm"]["mean_case_delta"] == pytest.approx(1.0)
        assert paired.by_method["deterministic"]["cases"] >= 2

        # False-trigger lower bound: invoked/total (1 invoked of 3 runs;
        # the unknown counts in the denominator), unknown share separately.
        assert paired.false_trigger_lower_bound == pytest.approx(1 / 3, abs=0.001)
        assert paired.skill_invoked_unknown_share == pytest.approx(1 / 3, abs=0.001)

    def test_no_inferential_below_20_cases(self):
        bench = compute_benchmark(_results(), [AgentType.OPENCODE], True)
        paired = bench.paired["opencode"]
        assert paired.inferential_enabled is False
        assert paired.mean_case_delta_ci_low is None
        assert bench.judge_overlap is None

    def test_inferential_enabled_at_20_cases(self):
        results = {}
        for i in range(25):
            results[f"c{i}-w"] = _run(f"C{i}", True, 1.0)
            results[f"c{i}-b"] = _run(f"C{i}", False, 0.5)
        bench = compute_benchmark(results, [AgentType.OPENCODE], True)
        paired = bench.paired["opencode"]
        assert paired.inferential_enabled is True
        assert paired.inferential_method == "case_bootstrap"
        assert paired.mean_case_delta_ci_low == pytest.approx(0.5)
        assert paired.mean_case_delta_ci_high == pytest.approx(0.5)


class TestRunAllRows:
    def test_explicit_units(self):
        manifest = {
            "agents": ["opencode"],
            "runs": 2,
            "baseline": True,
            "suites": [
                {
                    "skill": "demo",
                    "status": "ok",
                    "planned_cases": 3,
                    "summary": {
                        "runs_completed": 10,
                        "runs_failed_grading": 1,
                        "errors": 1,
                        "skipped_runs": 1,
                    },
                }
            ],
        }
        (row,) = _run_all_rows(manifest)
        assert row["planned"] == 12  # 3 cases x 2 arms x 2 runs
        assert row["completed"] == 10
        assert row["errors"] == 1
        assert row["incomplete"] == 0  # 12 - 10 - 1 - 1
        assert row["skipped"] == 1
        assert row["cases"] == 3

    def test_plan_only_has_no_phantom_incomplete(self):
        manifest = {
            "agents": ["opencode"],
            "runs": 3,
            "baseline": True,
            "plan_only": True,
            "suites": [{"skill": "demo", "status": "planned", "planned_cases": 2, "summary": {}}],
        }
        (row,) = _run_all_rows(manifest)
        assert row["planned"] == 12
        assert row["completed"] == 0
        assert row["incomplete"] == 0


class TestReportDeltaFirst:
    def test_markdown_delta_before_table(self, capsys):
        bench = compute_benchmark(_results(), [AgentType.OPENCODE], True)
        _print_markdown_report("iteration-1", bench.model_dump(), {})
        out = capsys.readouterr().out
        assert out.index("Delta (with_skill") < out.index("| Configuration |")
        assert "paired case-mean" in out

    def test_html_delta_before_table(self, capsys):
        bench = compute_benchmark(_results(), [AgentType.OPENCODE], True)
        _print_html_report("iteration-1", bench.model_dump(), {})
        out = capsys.readouterr().out
        assert out.index("Delta (with_skill") < out.index("<table>")
        assert "paired case-mean" in out

    def test_table_delta_before_table(self, capsys):
        bench = compute_benchmark(_results(), [AgentType.OPENCODE], True)
        _print_table_report("iteration-1", bench.model_dump(), {})
        out = capsys.readouterr().out
        assert out.index("Delta (with_skill") < out.index("Results Summary")
        assert "Paired Comparison" in out
        assert "with_skill" in out
        assert "without_skill" in out
        assert "(USD)" in out
        assert "0.0010" in out

    def test_paired_comparison_tables_present_in_markdown_and_html(self, capsys):
        from agent_skill_eval.reports.metrics import _paired_comparison_tables

        bench = compute_benchmark(_results(), [AgentType.OPENCODE], True).model_dump()
        tables = _paired_comparison_tables(bench)
        assert len(tables) == 1
        agent_name, rows = tables[0]
        assert agent_name == "opencode"
        metrics = [r[0] for r in rows]
        assert "Assertion pass rate (mean)" in metrics
        assert any(m.startswith("Full case pass (pass^") for m in metrics)
        assert "Duration — mean" in metrics
        assert "Tokens — mean" in metrics

        _print_markdown_report("iteration-1", bench, {})
        md_out = capsys.readouterr().out
        assert "Paired comparison (`opencode` — `with_skill` vs `without_skill`)" in md_out
        assert "| Metric | with_skill | without_skill | Delta (with - without) |" in md_out

        _print_html_report("iteration-1", bench, {})
        html_out = capsys.readouterr().out
        assert "Paired comparison" in html_out
        assert "Assertion pass rate (mean)" in html_out


class TestStrictAudit:
    def test_skill_rule_gaps(self):
        suite = EvalSuite(
            skill_name="demo",
            evals=[
                EvalCase(
                    id="c1",
                    prompt="p",
                    expected_output="o",
                    assertions=["The output mentions the allocated port range"],
                )
            ],
        )
        skill_text = (
            "---\nname: demo\ndescription: demo\n---\n"
            "- You must cite the allocated port range in every response.\n"
            "- Never overwrite the production database schema.\n"
        )
        warnings = skill_rule_gap_warnings(skill_text, suite)
        assert warnings and "no matching assertion" in warnings[0]

    def test_no_gaps_when_rules_covered(self):
        suite = EvalSuite(
            skill_name="demo",
            evals=[
                EvalCase(
                    id="c1",
                    prompt="p",
                    expected_output="o",
                    assertions=["The allocated port range is cited and the production database schema is preserved"],
                )
            ],
        )
        skill_text = "- You must cite the allocated port range.\n- Never overwrite the production database schema.\n"
        assert skill_rule_gap_warnings(skill_text, suite) == []
