"""Self-contained interactive HTML report renderers."""

from __future__ import annotations

import hashlib
import html
import json
import re
from pathlib import Path

from agent_skill_eval.reports.metrics import (
    PAIRED_COMPARISON_COLUMNS,
    REPORT_COLUMNS,
    _analysis_lines,
    _benchmark_deltas,
    _benchmark_rows,
    _delta_line,
    _format_pass_rate,
    _paired_comparison_tables,
    _paired_delta_suffix,
    _run_all_row_failed,
    _run_all_summary_line,
)
from agent_skill_eval.summary import leaf_config_dirs as _leaf_config_dirs


def _html(value) -> str:
    return html.escape(str(value), quote=True)


_HTML_CSS = (
    ":root{color-scheme:light dark}"
    "body{font-family:system-ui,-apple-system,'Segoe UI',sans-serif;margin:0 auto;max-width:76rem;"
    "padding:2rem clamp(1rem,4vw,3rem);line-height:1.55;color:#1f2328;background:#ffffff}"
    "h1{font-size:1.9rem;line-height:1.2;margin:0 0 1rem}"
    "h2{font-size:1.45rem;margin:2rem 0 .8rem;padding-bottom:.3rem;border-bottom:2px solid #d0d7de}"
    "h3{font-size:1.1rem;margin:1.4rem 0 .5rem}"
    "table{border-collapse:collapse;margin:1rem 0 1.5rem;width:100%;font-size:.95rem}"
    "th,td{border:1px solid #949494;padding:.5rem .7rem;text-align:left;vertical-align:top}"
    "th{background:#eef2f7;font-weight:600}"
    "tbody tr:nth-child(even){background:#f8fafc}"
    "tbody tr:hover{background:#eef2f7}"
    "code{background:#eff1f3;padding:.1rem .3rem;border-radius:4px;font-size:.92em}"
    "a{color:#0969da;text-decoration:none}a:hover{text-decoration:underline}"
    ".iteration,.eval-group{margin-bottom:2rem}"
    "details.run,div.run{border:1px solid #949494;border-left:6px solid #59636e;border-radius:6px;"
    "margin:.5rem 0;padding:.55rem .9rem;background:#ffffff}"
    "details.run[data-failed='true'],div.run[data-failed='true']{border-left-color:#cf222e;background:#fff5f5}"
    "details.run>summary{cursor:pointer;font-weight:600}"
    "details.assertion{margin:.4rem 0 .4rem 1rem}"
    "details.assertion>summary{cursor:pointer}"
    "details.assertion pre{white-space:pre-wrap;overflow-wrap:anywhere;overflow:auto;max-height:24rem;"
    "background:#f6f8fa;padding:.6rem;border-radius:4px}"
    ".failures-filter{background:#eef2f7;border-radius:8px;padding:.6rem .9rem;margin:.5rem 0 1.25rem}"
    ".failures-filter input{accent-color:#0969da;width:1rem;height:1rem;vertical-align:-2px}"
    ".status-ok{color:#116329;font-weight:600}"
    ".status-failed{color:#cf222e;font-weight:600}"
    ".status-warn{color:#9a6700;font-weight:600}"
    ".status-skipped{color:#59636e}"
    "@media (prefers-color-scheme: dark){"
    "body{background:#0d1117;color:#e6edf3}"
    "h2{border-bottom-color:#30363d}"
    "th{background:#161b22}"
    "tbody tr:nth-child(even){background:#151a21}"
    "tbody tr:hover{background:#1c2534}"
    "code{background:#1c2534}"
    "a{color:#58a6ff}"
    "details.run,div.run{background:#0d1117;border-color:#6e7681}"
    "details.run[data-failed='true'],div.run[data-failed='true']{background:#2b1418;border-left-color:#f85149}"
    "details.assertion pre{background:#161b22}"
    ".failures-filter{background:#161b22}"
    ".status-ok{color:#3fb950}.status-failed{color:#f85149}.status-warn{color:#d29922}"
    ".status-skipped{color:#8b949e}"
    "}"
    "@media print{"
    ".run,.eval-group{display:block !important}"
    "details:not([open])>*:not(summary){display:block}"
    "details{break-inside:avoid}"
    "}"
)

# Static script: the failures-only toggle plus anchor reveal. It contains no
# interpolated data; evidence text is only ever rendered escaped into the body.
_HTML_SCRIPT = """<script>
(function () {
  var toggle = document.getElementById('failures-only');
  var status = document.getElementById('filter-status');
  function apply() {
    if (!toggle) { return; }
    var only = toggle.checked;
    document.querySelectorAll('.run').forEach(function (el) {
      el.style.display = (!only || el.getAttribute('data-failed') === 'true') ? '' : 'none';
    });
    document.querySelectorAll('.eval-group').forEach(function (el) {
      var keep = el.getAttribute('data-failed') === 'true' || el.querySelector('.run[data-failed="true"]');
      el.style.display = (!only || keep) ? '' : 'none';
    });
    if (status) {
      var n = document.querySelectorAll('.run[data-failed="true"]').length;
      status.textContent = only ? ('Showing ' + n + ' failed run' + (n === 1 ? '' : 's')) : 'Showing all runs';
    }
  }
  function reveal(target) {
    if (!target) { return; }
    if (toggle && toggle.checked) { toggle.checked = false; }
    apply();
    var el = target;
    while (el) {
      if (el.tagName === 'DETAILS') { el.open = true; }
      el = el.parentElement;
    }
    target.querySelectorAll('details.run, details.assertion').forEach(function (d) { d.open = true; });
    if (!target.hasAttribute('tabindex')) { target.setAttribute('tabindex', '-1'); }
    target.focus();
  }
  if (toggle) {
    toggle.addEventListener('change', apply);
    apply();
  }
  document.querySelectorAll('a[href^="#"]').forEach(function (link) {
    link.addEventListener('click', function () {
      reveal(document.getElementById(link.getAttribute('href').slice(1)));
    });
  });
  if (window.location.hash) {
    reveal(document.getElementById(window.location.hash.slice(1)));
  }
})();
</script>"""


def _html_slug(*parts) -> str:
    slug = "-".join(str(p) for p in parts)
    slug = re.sub(r"[^A-Za-z0-9_-]+", "-", slug).strip("-").lower()
    return slug or "x"


def _html_run_anchor(iter_name: str, eval_name: str, agent: str, config_rel: str) -> str:
    # The slug is lossy (case/punctuation collapse), so append a short stable
    # hash of the exact parts to keep ids unique.
    raw = "\x00".join(str(p) for p in (iter_name, eval_name, agent, config_rel))
    digest = hashlib.sha1(raw.encode()).hexdigest()[:8]
    return f"run-{_html_slug(iter_name, eval_name, agent, config_rel)}-{digest}"


def _html_suite_anchor(idx: int, skill: str) -> str:
    return f"suite-{idx}-{_html_slug(skill)}"


def _html_cell(value, anchor: str | None = None, class_name: str | None = None) -> str:
    cls = f' class="{_html(class_name)}"' if class_name else ""
    if anchor:
        return f'<td{cls}><a href="#{_html(anchor)}">{_html(value)}</a></td>'
    return f"<td{cls}>{_html(value)}</td>"


def _print_html_head(title: str) -> None:
    print(
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{_html(title)}</title>"
        f"<style>{_HTML_CSS}</style></head><body>"
        f"<h1>{_html(title)}</h1>"
        '<p class="failures-filter"><label>'
        '<input type="checkbox" id="failures-only"> Failures only</label> '
        '<span id="filter-status" role="status" aria-live="polite"></span></p>'
        "<noscript><style>.failures-filter{display:none}</style></noscript>"
    )


def _print_html_script() -> None:
    print(_HTML_SCRIPT)


def _html_run_entries(iter_dir: Path, failures_only: bool = False):
    """Yield (eval_dir, agent_dir, config_dir, grading) for rendered runs.

    One shared traversal for the anchor map and the details printer, applying
    the same skip rules as the details rendering: the run needs a readable
    grading.json, and under failures_only it needs at least one failed
    assertion.
    """
    for eval_dir in sorted(iter_dir.glob("eval-*")):
        for agent_dir in sorted(eval_dir.iterdir()):
            if not agent_dir.is_dir():
                continue
            for config_dir in _leaf_config_dirs(agent_dir):
                grading_path = config_dir / "grading.json"
                if not grading_path.exists():
                    continue
                try:
                    with open(grading_path, encoding="utf-8") as f:
                        grading = json.load(f)
                except (OSError, json.JSONDecodeError):
                    continue
                if failures_only and not grading.get("summary", {}).get("failed", 0):
                    continue
                yield eval_dir, agent_dir, config_dir, grading


def _html_run_anchors(entries, iter_name: str) -> dict[str, str]:
    """First rendered run-detail anchor per benchmark config key (agent_config)."""
    anchors: dict[str, str] = {}
    for eval_dir, agent_dir, config_dir, _grading in entries:
        config_rel = str(config_dir.relative_to(agent_dir))
        key = f"{agent_dir.name}_{config_rel.split('/')[0]}"
        anchors.setdefault(key, _html_run_anchor(iter_name, eval_dir.name, agent_dir.name, config_rel))
    return anchors


def _print_html_report(
    iter_name: str, benchmark: dict, summary: dict, run_anchors: dict[str, str] | None = None
) -> None:
    print(f'<section class="iteration"><h2>{_html(iter_name)}</h2>')
    deltas = _benchmark_deltas(benchmark)
    if deltas:
        print("<h3>Delta (with_skill - without_skill)</h3><ul>")
        for agent, delta in deltas.items():
            delta_text = _delta_line(delta) + _paired_delta_suffix(benchmark, agent)
            print(f"<li><code>{_html(agent)}</code>: {_html(delta_text)}</li>")
        print("</ul>")
    for agent, paired_rows in _paired_comparison_tables(benchmark, summary):
        print(f"<h3>Paired comparison ({_html(agent)}: with_skill vs without_skill)</h3>")
        print("<table><thead><tr>")
        for column in PAIRED_COMPARISON_COLUMNS:
            print(f"<th>{_html(column)}</th>")
        print("</tr></thead><tbody>")
        for prow in paired_rows:
            print("<tr>" + "".join(_html_cell(cell) for cell in prow) + "</tr>")
        print("</tbody></table>")
    print("<table><thead><tr>")
    for column in REPORT_COLUMNS:
        print(f"<th>{_html(column)}</th>")
    print("</tr></thead><tbody>")
    for row in _benchmark_rows(benchmark):
        anchor = (run_anchors or {}).get(row[0])
        rate_match = re.match(r"\s*([0-9.]+)%", row[1]) if len(row) > 1 else None
        rate = float(rate_match.group(1)) if rate_match else None
        rate_class = None
        if rate is not None:
            rate_class = "status-ok" if rate >= 90 else "status-warn" if rate >= 50 else "status-failed"
        cells = [_html_cell(row[0], anchor)]
        if len(row) > 1:
            cells.append(_html_cell(row[1], class_name=rate_class))
            cells.extend(_html_cell(cell) for cell in row[2:])
        print("<tr>" + "".join(cells) + "</tr>")
    print("</tbody></table>")
    analysis = _analysis_lines(summary)
    if analysis:
        print("<h3>Skill analysis</h3><ul>")
        for line in analysis:
            print(f"<li>{_html(line)}</li>")
        print("</ul>")


def _print_html_eval_details(entries, iter_name: str, show_evidence: bool) -> None:
    groups: dict[str, list[str]] = {}
    for eval_dir, agent_dir, config_dir, grading in entries:
        summary = grading.get("summary", {})
        config_rel = str(config_dir.relative_to(agent_dir))
        label = f"{agent_dir.name}/{config_rel}"
        skipped = summary.get("skipped", 0)
        skipped_note = f", {skipped} skipped" if skipped else ""
        line = (
            f"{label}: {summary.get('passed', 0)}/{summary.get('total', 0)} passed "
            f"({summary.get('pass_rate', 0):.0%}{skipped_note})"
        )
        evidence_html = ""
        if show_evidence:
            failed = [result for result in grading.get("assertion_results", []) if not result.get("passed")]
            if failed:
                evidence_html = "".join(
                    '<details class="assertion" open><summary>'
                    f"<strong>{'SKIPPED' if result.get('skipped') else 'FAIL'}</strong> "
                    f"{_html(result.get('text'))}</summary>"
                    f'<pre tabindex="0">{_html(result.get("evidence"))}</pre>'
                    "</details>"
                    for result in failed
                )
        anchor = _html_run_anchor(iter_name, eval_dir.name, agent_dir.name, config_rel)
        has_failures = "true" if summary.get("failed", 0) else "false"
        if evidence_html:
            # --show-evidence means evidenced runs start expanded.
            run_html = (
                f'<details class="run" id="{_html(anchor)}" data-failed="{has_failures}" tabindex="-1" open>'
                f"<summary>{_html(line)}</summary>{evidence_html}</details>"
            )
        else:
            # Nothing to expand: render a plain element, not an empty details.
            run_html = (
                f'<div class="run" id="{_html(anchor)}" data-failed="{has_failures}" tabindex="-1">'
                f"<strong>{_html(line)}</strong></div>"
            )
        groups.setdefault(eval_dir.name, []).append(run_html)
    for eval_name, runs in groups.items():
        print(f'<section class="eval-group"><h3>{_html(eval_name)}</h3>{"".join(runs)}</section>')
    print("</section>")


def _print_run_all_html(manifest_path: Path, manifest: dict, rows: list[dict]) -> None:
    _print_html_head("agent-skill-eval run-all report")
    print(f"<p>{_html(manifest_path)}</p>")
    print(f"<p>{_html(_run_all_summary_line(manifest))}</p>")
    print("<table><thead><tr>")
    columns = [
        "Skill",
        "Status",
        "Planned",
        "Completed",
        "Failed Runs",
        "Errors",
        "Incomplete",
        "Skipped",
        "Duration",
        "Tokens",
        "Cost",
        "Pass Rates",
    ]
    for column in columns:
        print(f"<th>{_html(column)}</th>")
    print("</tr></thead><tbody>")
    suite_anchors = [
        _html_suite_anchor(idx, row["skill"]) if (row.get("failed_runs") or row.get("reason")) else None
        for idx, row in enumerate(rows)
    ]
    for idx, row in enumerate(rows):
        cells = [
            row["status"],
            row.get("planned", row.get("cases", "")),
            row["completed"],
            row["failed"],
            row["errors"],
            row.get("incomplete", 0),
            row.get("skipped", 0),
            row["duration"],
            row["tokens"],
            row["cost"],
            row["pass_rates"],
        ]
        status_class = {
            "ok": "status-ok",
            "failed_assertions": "status-failed",
            "failed": "status-failed",
            "error": "status-failed",
            "skipped": "status-skipped",
        }.get(str(row["status"]).lower())
        rendered = [_html_cell(row["skill"], suite_anchors[idx]), _html_cell(row["status"], class_name=status_class)]
        rendered.extend(_html_cell(cell) for cell in cells[1:])
        print("<tr>" + "".join(rendered) + "</tr>")
    print("</tbody></table>")
    for idx, row in enumerate(rows):
        failed_runs = row.get("failed_runs") or []
        if not failed_runs and not row.get("reason"):
            continue
        anchor = suite_anchors[idx]
        section_failed = "true" if _run_all_row_failed(row) else "false"
        print(
            f'<section class="eval-group" id="{_html(anchor)}" data-failed="{section_failed}" tabindex="-1">'
            f"<h2>{_html(row['skill'])}</h2>"
        )
        if row.get("reason"):
            print(f"<p>{_html(row['reason'])}</p>")
        for run_idx, run in enumerate(failed_runs):
            label = (
                f"{run.get('eval_id')} / {run.get('agent')} / "
                f"{'with_skill' if run.get('with_skill') else 'without_skill'}"
            )
            assertions = "".join(f"<li>{_html(a)}</li>" for a in run.get("failed_assertions") or [])
            run_id = f"{anchor}-run-{run_idx}"
            summary_html = f"<code>{_html(label)}</code>: {_html(_format_pass_rate(run.get('pass_rate')))}"
            if assertions:
                # Failed runs are shown expanded: they are the point of the section.
                print(
                    f'<details class="run" data-failed="true" id="{_html(run_id)}" tabindex="-1" open>'
                    f"<summary>{summary_html}</summary><ul>{assertions}</ul></details>"
                )
            else:
                print(
                    f'<div class="run" data-failed="true" id="{_html(run_id)}" tabindex="-1">'
                    f"<strong>{summary_html}</strong></div>"
                )
        print("</section>")
    _print_html_script()
    print("</body></html>")
