"""Regressions found in the first full Harbor run."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from agent_skill_eval.graders.llm_judge import build_judge_context
from agent_skill_eval.harbor.atif import raw_agent_text
from agent_skill_eval.harnesses import detect_skill_invocation
from agent_skill_eval.models import AgentType
from agent_skill_eval.redaction import redact_tree

SECRET = "test-secret-value-0123456789"


def _event(kind: str, **part) -> str:
    return json.dumps({"type": kind, "part": part})


def test_judge_always_sees_the_final_message(tmp_path: Path):
    transcript = "\n".join(
        [
            _event("tool_use", state={"output": "x" * 20_000}),
            _event("text", text="No changes to commit."),
            "# hook sample\n" * 3_000,
        ]
    )
    ctx = build_judge_context(workspace=None, output_dir=tmp_path, agent_output=transcript)
    assert "[final assistant message]\nNo changes to commit." in ctx["agent_output"]
    assert len(ctx["agent_output"]) <= 12_000


def test_judge_final_message_for_codex_and_claude(tmp_path: Path):
    for event in (
        {"type": "item.completed", "item": {"type": "agent_message", "text": "All done."}},
        {"type": "result", "result": "All done."},
    ):
        transcript = "a" * 20_000 + "\n" + json.dumps(event) + "\n" + "b" * 20_000
        ctx = build_judge_context(workspace=None, output_dir=tmp_path, agent_output=transcript)
        assert "[final assistant message]\nAll done." in ctx["agent_output"]


def test_short_output_is_unchanged(tmp_path: Path):
    ctx = build_judge_context(workspace=None, output_dir=tmp_path, agent_output="done")
    assert ctx["agent_output"] == "done"


def test_raw_agent_text_skips_the_opencode_snapshot_store(tmp_path: Path):
    agent = tmp_path / "agent"
    hooks = agent / "opencode-v2" / "xdg-data" / "opencode" / "snapshot" / "abc" / "hooks"
    hooks.mkdir(parents=True)
    (hooks / "pre-push.sample").write_text("HOOK SAMPLE", encoding="utf-8")
    (agent / "opencode-v2.txt").write_text("agent log", encoding="utf-8")
    assert raw_agent_text(tmp_path) == "agent log"


def _detect(*lines: str):
    return detect_skill_invocation(AgentType.OPENCODE, "\n".join(lines), "", "demo", [])


def test_clean_answer_without_tools_is_not_a_trigger():
    assert _detect(_event("text", text="Use 429."), _event("step_finish", reason="stop"))[0] is False


def test_unfinished_answer_without_tools_stays_unknown():
    assert _detect(_event("text", text="Use"))[0] is None
    assert _detect(_event("text", text="Use"), _event("step_finish", reason="length"))[0] is None
    assert _detect(_event("step_finish", reason="stop"))[0] is None


def test_redact_tree_masks_text_and_keeps_sqlite_readable(tmp_path: Path):
    (tmp_path / "log.txt").write_text(f"KEY={SECRET}", encoding="utf-8")
    db = tmp_path / "opencode.db"
    con = sqlite3.connect(db)
    con.execute("create table t (v text)")
    con.execute("insert into t values (?)", (f"KEY={SECRET}",))
    con.commit()
    con.close()

    assert redact_tree(tmp_path, [SECRET]) == 2
    assert SECRET.encode() not in db.read_bytes()
    con = sqlite3.connect(db)
    assert con.execute("select v from t").fetchone()[0] == "KEY=" + "*" * len(SECRET)
    con.close()
    assert redact_tree(tmp_path, [SECRET]) == 0
