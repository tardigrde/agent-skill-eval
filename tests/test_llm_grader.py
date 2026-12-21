from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest
import typer
from openai import BadRequestError, OpenAIError
from typer.testing import CliRunner

from agent_skill_eval.cli import (
    _append_manifest_rerun_context,
    _grader_candidate_overlap,
    _grader_settings,
    _validate_codex_sandbox,
    app,
)
from agent_skill_eval.config import ProfileConfig
from agent_skill_eval.graders import DEFAULT_GRADER_MODEL, JUDGE_MAX_OUTPUT_TOKENS, LLMGrader


class TestLLMGraderClient:
    def test_missing_api_key_raises(self, monkeypatch):
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)

        grader = LLMGrader()
        # Default endpoint is OpenRouter, pinned to its own key (Phase 0 B3).
        with pytest.raises(OpenAIError, match="OPENROUTER_API_KEY not set"):
            _ = grader.client

    def test_uses_openrouter_api_key(self, monkeypatch):
        monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)

        grader = LLMGrader()
        assert grader.client.api_key == "or-key"

    def test_openai_key_not_sent_to_default_openrouter_endpoint(self, monkeypatch):
        # Regression (Phase 0 B3): with no base URL configured the client
        # talks to OpenRouter, so an OpenAI key must not be resolved for it.
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        monkeypatch.setenv("OPENAI_API_KEY", "oa-key")

        grader = LLMGrader()
        with pytest.raises(OpenAIError, match="OPENROUTER_API_KEY not set"):
            _ = grader.client
        assert LLMGrader.has_credentials() is False

    def test_openai_key_used_for_openai_endpoint(self, monkeypatch):
        monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
        monkeypatch.setenv("OPENAI_API_KEY", "oa-key")

        grader = LLMGrader(base_url="https://api.openai.com/v1")
        assert grader.client.api_key == "oa-key"

    def test_uses_api_key_file(self, tmp_path, monkeypatch):
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        key_file = tmp_path / "grader.key"
        key_file.write_text("file-key\n")

        grader = LLMGrader(api_key_file=key_file)

        assert grader.client.api_key == "file-key"
        assert LLMGrader.has_credentials(key_file) is True

    def test_api_key_file_does_not_fall_back_to_env(self, tmp_path, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "env-key")
        missing_key_file = tmp_path / "missing.key"

        grader = LLMGrader(api_key_file=missing_key_file)

        with pytest.raises(OpenAIError, match="not readable"):
            _ = grader.client
        assert LLMGrader.has_credentials(missing_key_file) is False

    def test_allowed_models_rejects_unlisted_model(self):
        with pytest.raises(ValueError, match="not allowed"):
            LLMGrader(model="other/model", allowed_models=("allowed-model-a",))

    def test_allowed_models_accepts_listed_model(self):
        grader = LLMGrader(model="allowed-model-a", allowed_models=("allowed-model-a",))

        assert grader.model == "allowed-model-a"

    def test_custom_base_url(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "key")
        grader = LLMGrader(base_url="https://custom.api/v1")
        assert "custom.api" in str(grader.client.base_url)

    def test_default_base_url_is_openrouter(self, monkeypatch):
        monkeypatch.setenv("OPENROUTER_API_KEY", "key")
        grader = LLMGrader()
        assert "openrouter.ai" in str(grader.client.base_url)

    def test_env_base_url_override(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "key")
        monkeypatch.setenv("OPENAI_BASE_URL", "https://env-base.api/v1")
        grader = LLMGrader()
        assert "env-base.api" in str(grader.client.base_url)

    def test_client_is_cached(self, monkeypatch):
        monkeypatch.setenv("OPENROUTER_API_KEY", "key")
        grader = LLMGrader()
        client1 = grader.client
        client2 = grader.client
        assert client1 is client2


class TestLLMGraderGrade:
    def test_prompt_shape_and_success_parsing(self, tmp_path, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "fake-key")

        workspace = tmp_path / "workspace"
        workspace.mkdir()
        (workspace / "file1.py").write_text("print('hello')")
        (workspace / "file2.py").write_text("print('world')")

        output_dir = workspace / "with_skill" / "test_case"
        output_dir.mkdir(parents=True)

        mock_response = MagicMock()
        mock_response.choices = [
            MagicMock(
                message=MagicMock(
                    content=json.dumps(
                        {
                            "results": [
                                {"text": "The output contains hello", "passed": True, "evidence": "Found in file1.py"},
                                {"text": "A new file was created", "passed": False, "evidence": "No new file created"},
                            ]
                        }
                    )
                )
            )
        ]

        grader = LLMGrader()
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = mock_response
        grader._client = mock_client

        assertions = ["The output contains hello", "A new file was created"]
        results = grader.grade(
            assertions=assertions,
            agent_output="Finished successfully",
            output_dir=output_dir,
            expected_output="hello",
        )

        assert len(results) == 2
        assert results[0].text == "The output contains hello"
        assert results[0].passed is True
        assert results[0].evidence == "Found in file1.py"
        assert results[1].text == "A new file was created"
        assert results[1].passed is False
        assert results[1].evidence == "No new file created"

    def test_prompt_includes_expected_output_and_agent_output(self, tmp_path, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "fake-key")

        output_dir = tmp_path / "with_skill" / "test"
        output_dir.mkdir(parents=True)

        mock_response = MagicMock()
        mock_response.choices = [MagicMock(message=MagicMock(content=json.dumps({"results": []})))]

        grader = LLMGrader()
        captured_messages = []

        def capture_create(**kwargs):
            captured_messages.append(kwargs["messages"])
            return mock_response

        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = capture_create
        grader._client = mock_client

        grader.grade(
            assertions=["assertion 1"],
            agent_output="agent said hello",
            output_dir=output_dir,
            expected_output="expected world",
        )

        prompt = captured_messages[0][-1]["content"]
        assert "expected world" in prompt
        assert "agent said hello" in prompt
        assert "1. assertion 1" in prompt

    def test_judge_call_caps_output_tokens(self, tmp_path, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "fake-key")

        output_dir = tmp_path / "with_skill" / "test"
        output_dir.mkdir(parents=True)

        mock_response = MagicMock()
        mock_response.choices = [MagicMock(message=MagicMock(content=json.dumps({"results": []})))]
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = mock_response

        grader = LLMGrader()
        grader._client = mock_client
        grader.grade(assertions=["assertion 1"], agent_output="out", output_dir=output_dir, expected_output="exp")

        kwargs = mock_client.chat.completions.create.call_args.kwargs
        assert kwargs["max_tokens"] == 8192

    def test_empty_assertions_returns_empty(self, tmp_path):
        grader = LLMGrader()
        results = grader.grade(assertions=[], agent_output="out", output_dir=tmp_path, expected_output="exp")
        assert results == []

    def test_malformed_json_response(self, tmp_path, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "fake-key")

        mock_response = MagicMock()
        mock_response.choices = [MagicMock(message=MagicMock(content="This is not JSON!"))]

        grader = LLMGrader()
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = mock_response
        grader._client = mock_client

        assertions = ["Assert 1", "Assert 2"]
        results = grader.grade(
            assertions=assertions,
            agent_output="output",
            output_dir=tmp_path / "output_dir",
            expected_output="expected",
        )

        # Malformed JSON is treated as missing: one retry, then skipped.
        assert len(results) == 2
        for i, r in enumerate(results):
            assert r.text == assertions[i]
            assert r.passed is False
            assert r.skipped is True
            assert "did not return a result" in r.evidence

    def test_api_error_returns_fail_for_all_assertions(self, tmp_path, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "fake-key")

        grader = LLMGrader()
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = OpenAIError("Rate limit exceeded")
        grader._client = mock_client

        results = grader.grade(
            assertions=["A", "B", "C"],
            agent_output="out",
            output_dir=tmp_path,
            expected_output="exp",
        )

        assert len(results) == 3
        for r in results:
            assert r.passed is False
            assert "Rate limit exceeded" in r.evidence

    def test_partial_results_returns_fail_for_missing(self, tmp_path, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "fake-key")

        mock_response = MagicMock()
        mock_response.choices = [
            MagicMock(
                message=MagicMock(
                    content=json.dumps(
                        {
                            "results": [
                                {"text": "Assert 1", "passed": True, "evidence": "ok"},
                            ]
                        }
                    )
                )
            )
        ]

        grader = LLMGrader()
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = mock_response
        grader._client = mock_client

        results = grader.grade(
            assertions=["Assert 1", "Assert 2", "Assert 3"],
            agent_output="out",
            output_dir=tmp_path,
            expected_output="exp",
        )

        assert len(results) == 3
        assert results[0].text == "Assert 1"
        assert results[0].passed is True
        assert results[1].text == "Assert 2"
        assert results[1].passed is False
        assert "did not return" in results[1].evidence
        assert results[2].text == "Assert 3"
        assert results[2].passed is False
        assert "did not return" in results[2].evidence

    def test_dropped_assertion_recovered_by_retry(self, tmp_path, monkeypatch):
        """One retry with only the dropped assertions turns a would-be skip
        into a real verdict."""
        monkeypatch.setenv("OPENAI_API_KEY", "fake-key")

        def response_with(results):
            return MagicMock(choices=[MagicMock(message=MagicMock(content=json.dumps({"results": results})))])

        first = response_with([{"text": "Assert 1", "passed": True, "evidence": "ok"}])
        retry = response_with([{"text": "Assert 2", "passed": False, "evidence": "not found"}])

        grader = LLMGrader()
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = [first, retry]
        grader._client = mock_client

        results = grader.grade(
            assertions=["Assert 1", "Assert 2"],
            agent_output="out",
            output_dir=tmp_path,
            expected_output="exp",
        )

        assert mock_client.chat.completions.create.call_count == 2
        # The retry prompt only contains the dropped assertion.
        retry_prompt = mock_client.chat.completions.create.call_args_list[1].kwargs["messages"][-1]["content"]
        assert "Assert 2" in retry_prompt
        assert "1. Assert 1" not in retry_prompt
        assert len(results) == 2
        by_text = {r.text: r for r in results}
        assert by_text["Assert 1"].passed is True
        assert by_text["Assert 2"].passed is False
        assert not any(r.skipped for r in results)

    def test_retry_does_not_duplicate_already_answered_assertions(self, tmp_path, monkeypatch):
        """A retry that re-answers an already-graded assertion (or returns
        unrelated rows) must not add duplicate results."""
        monkeypatch.setenv("OPENAI_API_KEY", "fake-key")

        # Same response both times: answers Assert 1, never Assert 2.
        mock_response = MagicMock(
            choices=[
                MagicMock(
                    message=MagicMock(
                        content=json.dumps({"results": [{"text": "Assert 1", "passed": True, "evidence": "ok"}]})
                    )
                )
            ]
        )

        grader = LLMGrader()
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = mock_response
        grader._client = mock_client

        results = grader.grade(
            assertions=["Assert 1", "Assert 2"],
            agent_output="out",
            output_dir=tmp_path,
            expected_output="exp",
        )

        assert mock_client.chat.completions.create.call_count == 2
        assert len(results) == 2
        assert [r.text for r in results] == ["Assert 1", "Assert 2"]
        assert results[1].skipped is True

    def test_retry_api_error_falls_back_to_skip(self, tmp_path, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "fake-key")

        first = MagicMock(
            choices=[
                MagicMock(
                    message=MagicMock(
                        content=json.dumps({"results": [{"text": "Assert 1", "passed": True, "evidence": "ok"}]})
                    )
                )
            ]
        )

        grader = LLMGrader()
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = [first, OpenAIError("boom")]
        grader._client = mock_client

        results = grader.grade(
            assertions=["Assert 1", "Assert 2"],
            agent_output="out",
            output_dir=tmp_path,
            expected_output="exp",
        )

        assert len(results) == 2
        assert results[0].passed is True
        assert results[1].skipped is True
        assert "did not return" in results[1].evidence

    def test_missing_text_field_in_result(self, tmp_path, monkeypatch):
        """A malformed result row is dropped (not a whole-attempt crash);
        its assertion is retried and finally skipped, while leaving any
        valid rows intact."""
        monkeypatch.setenv("OPENAI_API_KEY", "fake-key")

        mock_response = MagicMock()
        mock_response.choices = [
            MagicMock(
                message=MagicMock(
                    content=json.dumps(
                        {
                            "results": [
                                {"passed": True, "evidence": "ok"},
                            ]
                        }
                    )
                )
            )
        ]

        grader = LLMGrader()
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = mock_response
        grader._client = mock_client

        results = grader.grade(
            assertions=["Assert 1"],
            agent_output="out",
            output_dir=tmp_path,
            expected_output="exp",
        )

        assert mock_client.chat.completions.create.call_count == 2
        assert len(results) == 1
        assert results[0].passed is False
        assert results[0].skipped is True
        assert "did not return" in results[0].evidence

    def test_non_dict_response_treated_as_all_missing(self, tmp_path, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "fake-key")

        mock_response = MagicMock()
        mock_response.choices = [MagicMock(message=MagicMock(content=json.dumps([1, 2, 3])))]

        grader = LLMGrader()
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = mock_response
        grader._client = mock_client

        results = grader.grade(
            assertions=["Assert 1"],
            agent_output="out",
            output_dir=tmp_path,
            expected_output="exp",
        )

        assert len(results) == 1
        assert results[0].skipped is True


class TestLLMGraderFileListing:
    def test_file_listing_bounded_at_50(self, tmp_path):
        grader = LLMGrader()
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        for i in range(60):
            (workspace / f"file_{i:02d}.txt").write_text(f"content {i}")

        file_listing = grader._list_workspace_files(workspace)
        lines = file_listing.strip().split("\n")
        assert len(lines) == 50

    def test_file_listing_excludes_git(self, tmp_path):
        grader = LLMGrader()
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        (workspace / "real.txt").write_text("content")
        git_dir = workspace / ".git"
        git_dir.mkdir()
        (git_dir / "config").write_text("config")

        file_listing = grader._list_workspace_files(workspace)
        assert "real.txt" in file_listing
        assert ".git" not in file_listing

    def test_file_listing_shows_sizes(self, tmp_path):
        grader = LLMGrader()
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        (workspace / "data.txt").write_text("hello")

        file_listing = grader._list_workspace_files(workspace)
        assert "data.txt" in file_listing
        assert "bytes" in file_listing

    def test_empty_workspace_returns_placeholder(self, tmp_path):
        grader = LLMGrader()
        workspace = tmp_path / "empty"
        workspace.mkdir()

        file_listing = grader._list_workspace_files(workspace)
        assert file_listing == "(empty workspace)"


def _judge_payload(rows):
    return json.dumps({"results": rows})


class TestResponsesGrader:
    def _grader_with_mock(self, mock_response):
        grader = LLMGrader(model="muse-ember-1.1", base_url="https://api.meta.ai/v1/responses", api="responses")
        mock_client = MagicMock()
        mock_client.responses.create.return_value = mock_response
        grader._client = mock_client
        return grader, mock_client

    def test_request_shape_and_parsing(self, tmp_path):
        grader, mock_client = self._grader_with_mock(
            MagicMock(
                output_text=_judge_payload(
                    [{"text": "The output contains hello", "passed": True, "evidence": "seen in output"}]
                )
            )
        )
        output_dir = tmp_path / "with_skill" / "test"
        output_dir.mkdir(parents=True)

        results = grader.grade(
            assertions=["The output contains hello"],
            agent_output="hello there",
            output_dir=output_dir,
            expected_output="hello",
        )

        assert len(results) == 1
        assert results[0].passed is True
        assert results[0].evidence == "seen in output"
        kwargs = mock_client.responses.create.call_args.kwargs
        assert kwargs["model"] == "muse-ember-1.1"
        assert "strict grader" in kwargs["instructions"]
        assert "The output contains hello" in kwargs["input"]
        assert kwargs["max_output_tokens"] == JUDGE_MAX_OUTPUT_TOKENS
        assert kwargs["temperature"] == 0
        assert kwargs["text"] == {"format": {"type": "json_object"}}

    def test_api_inferred_from_base_url_suffix_and_normalized(self):
        responses_grader = LLMGrader(base_url="https://api.meta.ai/v1/responses")
        assert responses_grader.api == "responses"
        assert responses_grader.base_url == "https://api.meta.ai/v1"

        chat_grader = LLMGrader(base_url="https://example.com/v1/chat/completions")
        assert chat_grader.api == "chat-completions"
        assert chat_grader.base_url == "https://example.com/v1"

    def test_responses_key_precedence_and_fallback(self, monkeypatch):
        monkeypatch.setenv("RESPONSES_API_BASE_URL", "https://api.meta.ai/v1/responses")
        monkeypatch.setenv("RESPONSES_API_API_KEY", "resp-key")
        monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
        grader = LLMGrader(api="responses")
        assert grader._resolve_api_key() == "resp-key"
        assert LLMGrader.has_credentials(api="responses") is True

        monkeypatch.delenv("RESPONSES_API_API_KEY")
        monkeypatch.setenv("AGENTIC_CHAT_API_KEY", "agentic-key")
        assert grader._resolve_api_key() == "agentic-key"

    def test_responses_missing_key_raises(self, monkeypatch):
        for name in ("RESPONSES_API_API_KEY", "AGENTIC_CHAT_API_KEY", "OPENROUTER_API_KEY", "OPENAI_API_KEY"):
            monkeypatch.delenv(name, raising=False)
        grader = LLMGrader(base_url="https://api.meta.ai/v1/responses", api="responses")
        with pytest.raises(OpenAIError, match="RESPONSES_API_API_KEY"):
            grader._resolve_api_key()
        assert LLMGrader.has_credentials(api="responses") is False

    def test_invalid_api_rejected(self):
        with pytest.raises(ValueError, match="not supported"):
            LLMGrader(api="bogus")

    def test_dropped_assertion_recovered_by_retry(self, tmp_path):
        grader, mock_client = self._grader_with_mock(None)
        mock_client.responses.create.side_effect = [
            MagicMock(output_text=_judge_payload([{"text": "first", "passed": True, "evidence": "e1"}])),
            MagicMock(output_text=_judge_payload([{"text": "second", "passed": False, "evidence": "e2"}])),
        ]
        output_dir = tmp_path / "with_skill" / "test"
        output_dir.mkdir(parents=True)

        results = grader.grade(
            assertions=["first", "second"],
            agent_output="out",
            output_dir=output_dir,
            expected_output="exp",
        )

        assert [r.text for r in results] == ["first", "second"]
        assert mock_client.responses.create.call_count == 2

    def test_reply_parsed_from_output_parts(self, tmp_path):
        part = MagicMock(type="output_text", text=_judge_payload([{"text": "a1", "passed": True, "evidence": "e"}]))
        mock_response = MagicMock(output_text="", output=[MagicMock(content=[part])])
        grader, _ = self._grader_with_mock(mock_response)
        output_dir = tmp_path / "with_skill" / "test"
        output_dir.mkdir(parents=True)

        results = grader.grade(
            assertions=["a1"],
            agent_output="out",
            output_dir=output_dir,
            expected_output="exp",
        )

        assert len(results) == 1
        assert results[0].passed is True

    def test_code_fenced_reply_parsed(self, tmp_path):
        payload = _judge_payload([{"text": "a1", "passed": True, "evidence": "e"}])
        grader, _ = self._grader_with_mock(MagicMock(output_text=f"```json\n{payload}\n```"))
        output_dir = tmp_path / "with_skill" / "test"
        output_dir.mkdir(parents=True)

        results = grader.grade(
            assertions=["a1"],
            agent_output="out",
            output_dir=output_dir,
            expected_output="exp",
        )

        assert len(results) == 1
        assert results[0].passed is True

    def test_one_line_code_fence_parsed(self, tmp_path):
        payload = _judge_payload([{"text": "a1", "passed": True, "evidence": "e"}])
        grader, _ = self._grader_with_mock(MagicMock(output_text=f"```json{payload}```"))
        output_dir = tmp_path / "with_skill" / "test"
        output_dir.mkdir(parents=True)

        results = grader.grade(
            assertions=["a1"],
            agent_output="out",
            output_dir=output_dir,
            expected_output="exp",
        )

        assert len(results) == 1
        assert results[0].passed is True

    def test_chat_code_fence_parsed(self, tmp_path, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "fake-key")
        payload = _judge_payload([{"text": "a1", "passed": True, "evidence": "e"}])
        mock_response = MagicMock()
        mock_response.choices = [MagicMock(message=MagicMock(content=f"```json\n{payload}\n```"))]
        grader = LLMGrader()
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = mock_response
        grader._client = mock_client
        output_dir = tmp_path / "with_skill" / "test"
        output_dir.mkdir(parents=True)

        results = grader.grade(
            assertions=["a1"],
            agent_output="out",
            output_dir=output_dir,
            expected_output="exp",
        )

        assert len(results) == 1
        assert results[0].passed is True

    def test_empty_reply_retries_then_succeeds(self, tmp_path):
        grader, mock_client = self._grader_with_mock(None)
        incomplete = MagicMock(
            output_text="",
            status="incomplete",
            incomplete_details={"reason": "max_output_tokens"},
            error=None,
        )
        good = MagicMock(output_text=_judge_payload([{"text": "a1", "passed": True, "evidence": "e"}]))
        mock_client.responses.create.side_effect = [incomplete, good]
        output_dir = tmp_path / "with_skill" / "test"
        output_dir.mkdir(parents=True)

        results = grader.grade(
            assertions=["a1"],
            agent_output="out",
            output_dir=output_dir,
            expected_output="exp",
        )

        assert len(results) == 1
        assert results[0].passed is True
        assert mock_client.responses.create.call_count == 2

    def _bad_request(self):
        # The SDK constructor needs a real httpx response, which is not in
        # the test env; the adapter only matches on the exception type.
        return BadRequestError.__new__(BadRequestError)

    def test_bad_request_falls_back_without_text_param(self, tmp_path):
        grader, mock_client = self._grader_with_mock(None)
        good = MagicMock(output_text=_judge_payload([{"text": "a1", "passed": True, "evidence": "e"}]))
        mock_client.responses.create.side_effect = [self._bad_request(), good]
        output_dir = tmp_path / "with_skill" / "test"
        output_dir.mkdir(parents=True)

        results = grader.grade(
            assertions=["a1"],
            agent_output="out",
            output_dir=output_dir,
            expected_output="exp",
        )

        assert results[0].passed is True
        second_kwargs = mock_client.responses.create.call_args_list[1].kwargs
        assert "text" not in second_kwargs
        assert second_kwargs["temperature"] == 0

    def test_bad_request_falls_back_without_temperature(self, tmp_path):
        grader, mock_client = self._grader_with_mock(None)
        good = MagicMock(output_text=_judge_payload([{"text": "a1", "passed": True, "evidence": "e"}]))
        mock_client.responses.create.side_effect = [self._bad_request(), self._bad_request(), good]
        output_dir = tmp_path / "with_skill" / "test"
        output_dir.mkdir(parents=True)

        results = grader.grade(
            assertions=["a1"],
            agent_output="out",
            output_dir=output_dir,
            expected_output="exp",
        )

        assert results[0].passed is True
        third_kwargs = mock_client.responses.create.call_args_list[2].kwargs
        assert "text" not in third_kwargs
        assert "temperature" not in third_kwargs

    def test_dict_shaped_output_parts_parsed(self, tmp_path):
        payload = _judge_payload([{"text": "a1", "passed": True, "evidence": "e"}])
        mock_response = MagicMock(
            output_text=None,
            output=[{"content": [{"type": "text", "text": payload}]}],
        )
        grader, _ = self._grader_with_mock(mock_response)
        output_dir = tmp_path / "with_skill" / "test"
        output_dir.mkdir(parents=True)

        results = grader.grade(
            assertions=["a1"],
            agent_output="out",
            output_dir=output_dir,
            expected_output="exp",
        )

        assert len(results) == 1
        assert results[0].passed is True

    def test_responses_key_not_sent_to_openrouter_base(self, monkeypatch):
        monkeypatch.setenv("RESPONSES_API_API_KEY", "resp-key")
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        grader = LLMGrader(base_url="https://openrouter.ai/api/v1", api="responses")

        assert LLMGrader.has_credentials(api="responses", base_url="https://openrouter.ai/api/v1") is False
        with pytest.raises(OpenAIError, match="OPENROUTER_API_KEY"):
            grader._resolve_api_key()

    def test_empty_responses_key_falls_through_to_agentic(self, monkeypatch):
        monkeypatch.setenv("RESPONSES_API_API_KEY", "")
        monkeypatch.setenv("AGENTIC_CHAT_API_KEY", "agentic-key")
        monkeypatch.setenv("RESPONSES_API_BASE_URL", "https://api.meta.ai/v1/responses")
        grader = LLMGrader(api="responses")

        assert grader._resolve_api_key() == "agentic-key"

    def test_direct_grader_adopts_responses_env(self, monkeypatch):
        monkeypatch.setenv("RESPONSES_API_BASE_URL", "https://api.meta.ai/v1/responses")
        monkeypatch.setenv("RESPONSES_API_MODEL", "muse-ember-1.1")
        monkeypatch.setenv("RESPONSES_API_API_KEY", "resp-key")
        monkeypatch.delenv("OPENAI_BASE_URL", raising=False)

        grader = LLMGrader()

        assert grader.api == "responses"
        assert grader.model == "muse-ember-1.1"
        assert grader.base_url == "https://api.meta.ai/v1"

    def test_client_base_url_normalized_from_env_suffix(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "key")
        monkeypatch.setenv("OPENAI_BASE_URL", "https://env-base.api/v1/responses")

        grader = LLMGrader()

        assert grader.api == "responses"
        assert str(grader.client.base_url).rstrip("/").endswith("/v1")


class TestGraderSettings:
    def _settings(self, **overrides):
        kwargs = {
            "grader_model": DEFAULT_GRADER_MODEL,
            "grader_base_url": None,
            "grader_key_file": None,
        }
        kwargs.update(overrides)
        return _grader_settings(**kwargs)

    def test_auto_uses_responses_env(self, monkeypatch):
        monkeypatch.setenv("RESPONSES_API_BASE_URL", "https://api.meta.ai/v1/responses")
        monkeypatch.setenv("RESPONSES_API_MODEL", "muse-ember-1.1")
        monkeypatch.setenv("RESPONSES_API_API_KEY", "resp-key")
        monkeypatch.delenv("OPENAI_BASE_URL", raising=False)

        settings = self._settings(grader_model=None)

        assert settings["api"] == "responses"
        assert settings["model"] == "muse-ember-1.1"
        assert settings["base_url"] == "https://api.meta.ai/v1"

    def test_explicit_chat_flag_ignores_responses_env(self, monkeypatch):
        monkeypatch.setenv("RESPONSES_API_BASE_URL", "https://api.meta.ai/v1/responses")
        monkeypatch.setenv("RESPONSES_API_MODEL", "muse-ember-1.1")

        settings = self._settings(grader_api="chat-completions")

        assert settings["api"] == "chat-completions"
        assert settings["model"] == DEFAULT_GRADER_MODEL
        assert settings["base_url"] is None

    def test_explicit_model_and_base_win_over_env(self, monkeypatch):
        monkeypatch.setenv("RESPONSES_API_MODEL", "muse-ember-1.1")
        monkeypatch.setenv("RESPONSES_API_BASE_URL", "https://api.meta.ai/v1/responses")

        settings = self._settings(grader_model="other/model", grader_base_url="https://api.meta.ai/v1/responses")

        assert settings["api"] == "responses"
        assert settings["model"] == "other/model"
        assert settings["base_url"] == "https://api.meta.ai/v1"

    def test_agentic_chat_env_fallback(self, monkeypatch):
        monkeypatch.setenv("AGENTIC_CHAT_BASE_URL", "https://api.meta.ai/v1/responses")
        monkeypatch.setenv("AGENTIC_CHAT_MODEL", "muse-ember-1.1")

        settings = self._settings(grader_model=None)

        assert settings["api"] == "responses"
        assert settings["model"] == "muse-ember-1.1"

    def test_disabled_model_stays_disabled(self, monkeypatch):
        monkeypatch.setenv("RESPONSES_API_MODEL", "muse-ember-1.1")
        monkeypatch.setenv("RESPONSES_API_BASE_URL", "https://api.meta.ai/v1/responses")

        settings = self._settings(grader_model="")

        assert settings["model"] == ""

    def test_profile_pins_chat_completions_over_ambient_responses_env(self, monkeypatch):
        monkeypatch.setenv("RESPONSES_API_BASE_URL", "https://api.meta.ai/v1/responses")
        monkeypatch.setenv("RESPONSES_API_MODEL", "muse-ember-1.1")
        profile = ProfileConfig(
            name="local-chat",
            grader_model="my-local-model",
            grader_base_url="http://localhost:8080/api",
            grader_api="chat-completions",
            grader_allowed_models=["my-local-model"],
        )

        settings = self._settings(grader_model=None, profile=profile)

        assert settings["api"] == "chat-completions"
        assert settings["model"] == "my-local-model"
        assert settings["base_url"] == "http://localhost:8080/api"

    def test_profile_rejects_disallowed_model(self):
        profile = ProfileConfig(
            name="restricted",
            grader_model="allowed-judge",
            grader_allowed_models=["allowed-judge"],
        )
        with pytest.raises(typer.Exit) as excinfo:
            self._settings(grader_model="other/model", profile=profile)
        assert excinfo.value.exit_code == 1

    def test_invalid_api_rejected(self):
        with pytest.raises(typer.Exit) as excinfo:
            self._settings(grader_api="bogus")
        assert excinfo.value.exit_code == 1

    def test_explicit_default_model_string_wins_over_env(self, monkeypatch):
        monkeypatch.setenv("RESPONSES_API_MODEL", "muse-ember-1.1")
        monkeypatch.setenv("RESPONSES_API_BASE_URL", "https://api.meta.ai/v1/responses")

        settings = self._settings(grader_model=DEFAULT_GRADER_MODEL)

        assert settings["api"] == "responses"
        assert settings["model"] == DEFAULT_GRADER_MODEL

    def test_empty_env_model_does_not_override_default(self, monkeypatch):
        monkeypatch.setenv("RESPONSES_API_MODEL", "")
        monkeypatch.setenv("RESPONSES_API_BASE_URL", "https://api.meta.ai/v1/responses")

        settings = self._settings(grader_model=None)

        assert settings["model"] == DEFAULT_GRADER_MODEL


class TestGraderCliAndManifest:
    def test_doctor_reports_responses_backend(self):
        result = CliRunner().invoke(
            app,
            ["doctor", "--agent", "fake", "--grader-api", "responses"],
            env={
                "RESPONSES_API_BASE_URL": "https://api.meta.ai/v1/responses",
                "RESPONSES_API_MODEL": "muse-ember-1.1",
                "RESPONSES_API_API_KEY": "resp-key",
            },
        )
        assert result.exit_code == 0
        assert "Responses API" in result.output
        assert "muse-ember-1.1" in result.output

    def test_doctor_rejects_bogus_grader_api(self):
        result = CliRunner().invoke(app, ["doctor", "--grader-api", "bogus"])
        assert result.exit_code == 1
        assert "only allows" in result.output

    def test_rerun_context_reemits_grader_api(self):
        args: list[str] = []
        _append_manifest_rerun_context(args, {"grader_api": "responses", "grader_model": "muse-ember-1.1"}, "opencode")
        assert "--grader-api" in args
        assert args[args.index("--grader-api") + 1] == "responses"

    def test_rerun_context_pins_chat_for_old_manifests(self):
        args: list[str] = []
        _append_manifest_rerun_context(args, {"grader_model": "some/model"}, "opencode")
        assert args[args.index("--grader-api") + 1] == "chat-completions"

    def test_validate_codex_sandbox(self, monkeypatch):
        # Outside CI the explicit value is accepted (CI=true in GitHub
        # Actions would trip the Phase 0 danger-full-access gate).
        monkeypatch.delenv("CI", raising=False)
        monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
        assert _validate_codex_sandbox("danger-full-access") == "danger-full-access"
        assert _validate_codex_sandbox(None) is None
        with pytest.raises(typer.Exit) as excinfo:
            _validate_codex_sandbox("bogus")
        assert excinfo.value.exit_code == 1

    def test_grader_candidate_overlap_strips_provider_prefix(self):
        from agent_skill_eval.models import AgentType

        overlap = _grader_candidate_overlap(
            "muse-ember-1.1",
            {AgentType.OPENCODE: "meta/muse-ember-1.1", AgentType.CODEX: "gpt-6-luna"},
        )
        assert overlap is not None
        assert "opencode" in overlap

    def test_grader_candidate_no_overlap_when_models_differ(self):
        from agent_skill_eval.models import AgentType

        assert _grader_candidate_overlap("muse-ember-1.1", {AgentType.CODEX: "gpt-6-luna"}) is None
        assert _grader_candidate_overlap("", {AgentType.OPENCODE: "meta/muse-ember-1.1"}) is None
