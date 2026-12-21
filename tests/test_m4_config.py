"""Milestone 4 tests: OSS TOML config profiles, OpenCode discovery, secret hygiene."""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

import pytest
from typer.testing import CliRunner

import agent_skill_eval.cli as cli_pkg
import agent_skill_eval.graders as graders_pkg
from agent_skill_eval.cli import _append_manifest_rerun_context, app
from agent_skill_eval.config import (
    ProfileConfig,
    discover_opencode_endpoint,
    list_opencode_providers,
    list_profiles,
    resolve_profile,
    resolve_profile_opencode_endpoint,
    strip_jsonc,
)
from agent_skill_eval.graders import LLMGrader
from agent_skill_eval.redaction import clear_runtime_secrets, credential_values, redact_text


def _seed_opencode_v2(tmp_path: Path, *, cred_type: str = "key", key_val: str | None = None):
    resolved_val = key_val or "sk-opencode-test-key-123456"
    cfg_dir = tmp_path / "cfg"
    data_dir = tmp_path / "data"
    cfg_dir.mkdir()
    data_dir.mkdir()

    (cfg_dir / "opencode.jsonc").write_text(
        """
        {
          // JSONC line comment with URL https://ignored.example
          "model": "acme-llm/DeepSeek-V4.1-Flash",
          /* block comment */
          "providers": {
            "acme-llm": {
              "name": "Acme LLM",
              "package": "aisdk:@ai-sdk/openai-compatible",
              "settings": {
                "baseURL": "https://llm.acme.example/v1",
              },
              "models": {
                "DeepSeek-V4.1-Flash": { "name": "DeepSeek V4.1 Flash" },
              },
            },
            "anthropic-only": {
              "name": "Non-OpenAI",
              "package": "@ai-sdk/anthropic",
              "settings": { "baseURL": "https://anthropic.example" },
              "models": { "claude": {} },
            },
          },
        }
        """,
        encoding="utf-8",
    )

    db_path = data_dir / "opencode.db"
    con = sqlite3.connect(db_path)
    con.execute(
        """
        CREATE TABLE credential (
            id TEXT PRIMARY KEY,
            integration_id TEXT NOT NULL,
            label TEXT NOT NULL,
            value TEXT NOT NULL,
            active INTEGER,
            time_created INTEGER NOT NULL,
            time_updated INTEGER NOT NULL
        )
        """
    )
    payload = (
        {"type": "oauth", "access": "oauth-access-token-123456"}
        if cred_type == "oauth"
        else {"type": cred_type, "key": resolved_val}
    )
    con.execute(
        "INSERT INTO credential VALUES (?, ?, ?, ?, ?, ?, ?)",
        ("cred-1", "acme-llm", "Acme", json.dumps(payload), 1, 100, 200),
    )
    con.commit()
    con.close()
    return cfg_dir, data_dir


class TestOpenCodeDiscovery:
    def teardown_method(self):
        clear_runtime_secrets()

    def test_strip_jsonc_preserves_urls_and_strips_comments_and_trailing_commas(self):
        raw = '{"url": "https://example.com/a//b", /* comment */ "x": [1, 2,], // eol\n}'
        parsed = json.loads(strip_jsonc(raw))
        assert parsed == {"url": "https://example.com/a//b", "x": [1, 2]}

    def test_discovers_v2_db_endpoint_without_mutating_env_and_redacts_secret(self, tmp_path):
        secret = "sk-opencode-super-secret-value-999"
        cfg_dir, data_dir = _seed_opencode_v2(tmp_path, key_val=secret)
        env_before = dict(os.environ)

        ep = discover_opencode_endpoint(config_dir=cfg_dir, data_dir=data_dir)

        assert ep.provider_id == "acme-llm"
        assert ep.model_id == "DeepSeek-V4.1-Flash"
        assert ep.full_model == "acme-llm/DeepSeek-V4.1-Flash"
        assert ep.base_url == "https://llm.acme.example/v1"
        assert ep.api_shape == "chat-completions"
        assert ep.api_key == secret
        assert ep.source == "opencode.db:acme-llm"
        # Secret never leaks into repr() or os.environ, and is scrubbed by redaction.
        assert secret not in repr(ep)
        assert dict(os.environ) == env_before
        assert secret in credential_values()
        assert secret not in redact_text(f"Authorization: Bearer {secret}", credential_values())

    def test_discovers_v1_auth_json_fallback(self, tmp_path):
        cfg_dir = tmp_path / "cfg"
        data_dir = tmp_path / "data"
        cfg_dir.mkdir()
        data_dir.mkdir()
        (cfg_dir / "opencode.json").write_text(
            json.dumps(
                {
                    "model": "v1prov/model-x",
                    "provider": {
                        "v1prov": {
                            "npm": "@ai-sdk/openai-compatible",
                            "options": {"baseURL": "https://v1.example/v1"},
                            "models": {"model-x": {}},
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        (data_dir / "auth.json").write_text(
            json.dumps({"v1prov": {"type": "api", "key": "sk-v1-auth-json-key-123456"}}),
            encoding="utf-8",
        )

        ep = discover_opencode_endpoint(config_dir=cfg_dir, data_dir=data_dir)
        assert ep.base_url == "https://v1.example/v1"
        assert ep.api_key == "sk-v1-auth-json-key-123456"
        assert ep.source == "auth.json:v1prov"

    def test_rejects_oauth_credentials(self, tmp_path):
        cfg_dir, data_dir = _seed_opencode_v2(tmp_path, cred_type="oauth")
        with pytest.raises(ValueError, match="OAuth"):
            discover_opencode_endpoint(config_dir=cfg_dir, data_dir=data_dir)

    def test_rejects_non_openai_compatible_sdk(self, tmp_path):
        cfg_dir, data_dir = _seed_opencode_v2(tmp_path)
        with pytest.raises(ValueError, match="not an OpenAI-compatible SDK"):
            discover_opencode_endpoint("anthropic-only/claude", config_dir=cfg_dir, data_dir=data_dir)

    def test_list_opencode_providers_returns_non_secret_metadata(self, tmp_path):
        cfg_dir, _ = _seed_opencode_v2(tmp_path)
        providers = list_opencode_providers(config_dir=cfg_dir)
        ids = [p["provider_id"] for p in providers]
        assert ids == ["acme-llm", "anthropic-only"]


class TestTomlProfiles:
    def test_project_overrides_user_config_precedence(self, tmp_path):
        user_cfg = tmp_path / "user-config.toml"
        user_cfg.write_text(
            """
default_profile = "team"

[profiles.team]
grader_model = "user-model"
grader_base_url = "https://user.example/v1"
grader_key_env = "USER_JUDGE_KEY"
""",
            encoding="utf-8",
        )
        project_dir = tmp_path / "proj"
        project_dir.mkdir()
        (project_dir / "ase.toml").write_text(
            """
[profiles.team]
grader_model = "project-model"
""",
            encoding="utf-8",
        )

        profile = resolve_profile(None, cwd=project_dir, user_config_path=user_cfg)
        assert profile is not None
        assert profile.name == "team"
        assert profile.grader_model == "project-model"
        assert profile.grader_base_url == "https://user.example/v1"
        assert profile.grader_key_env == "USER_JUDGE_KEY"
        assert "opencode" in list_profiles(cwd=project_dir, user_config_path=user_cfg)

    def test_builtin_opencode_profile_exists_without_toml(self, tmp_path):
        profile = resolve_profile("opencode", cwd=tmp_path, user_config_path=tmp_path / "none.toml")
        assert profile is not None
        assert profile.grader_source == "opencode"
        assert profile.agents == ["opencode"]

    def test_cross_origin_grader_base_url_refuses_opencode_token(self, tmp_path):
        cfg_dir, data_dir = _seed_opencode_v2(tmp_path)
        profile = ProfileConfig(name="opencode", grader_source="opencode")
        with pytest.raises(ValueError, match="Refusing to attach OpenCode credentials"):
            resolve_profile_opencode_endpoint(
                profile,
                cli_base_url="https://other-host.example/v1",
                opencode_config_dir=cfg_dir,
                opencode_data_dir=data_dir,
            )

    def test_explicit_api_key_and_key_env_in_llm_grader(self, monkeypatch):
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.setenv("CUSTOM_JUDGE_KEY", "sk-custom-env-key-123456")

        g_direct = LLMGrader(base_url="https://llm.acme.example/v1", api_key="sk-direct-1234567890")
        assert g_direct._resolve_api_key() == "sk-direct-1234567890"
        assert LLMGrader.has_credentials(base_url="https://llm.acme.example/v1", api_key="sk-direct-1234567890")

        g_env = LLMGrader(base_url="https://llm.acme.example/v1", api_key_env="CUSTOM_JUDGE_KEY")
        assert g_env._resolve_api_key() == "sk-custom-env-key-123456"
        assert LLMGrader.has_credentials(base_url="https://llm.acme.example/v1", api_key_env="CUSTOM_JUDGE_KEY")


class TestOpenWebUIRemovedAndMigration:
    def test_no_hardcoded_openwebui_symbols_in_public_packages(self):
        for attr in ("OPENWEBUI_GRADER_BASE_URL", "OPENWEBUI_GRADER_MODEL", "OPENWEBUI_GRADER_MODELS"):
            assert not hasattr(graders_pkg, attr)
        assert not hasattr(cli_pkg, "OPENWEBUI_GRADER_KEY_FILE")

    def test_legacy_manifest_with_grader_openwebui_raises_clean_migration_error(self):
        with pytest.raises(ValueError, match="removed '--grader-openwebui'"):
            _append_manifest_rerun_context([], {"grader_openwebui": True}, "opencode")

    def test_manifest_with_profile_emits_profile_flag(self):
        args: list[str] = []
        _append_manifest_rerun_context(args, {"profile": "opencode", "grader_api": "chat-completions"}, "opencode")
        assert "--profile" in args
        assert args[args.index("--profile") + 1] == "opencode"

    def test_doctor_with_opencode_profile_uses_discovered_credentials(self, tmp_path, monkeypatch):
        cfg_dir, data_dir = _seed_opencode_v2(tmp_path)
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
        monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
        (tmp_path / "opencode").symlink_to(cfg_dir)
        # XDG_CONFIG_HOME/opencode -> cfg_dir, XDG_DATA_HOME/opencode -> data_dir
        xdg_cfg = tmp_path / "xdg_cfg"
        xdg_data = tmp_path / "xdg_data"
        xdg_cfg.mkdir()
        xdg_data.mkdir()
        (xdg_cfg / "opencode").symlink_to(cfg_dir)
        (xdg_data / "opencode").symlink_to(data_dir)
        monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg_cfg))
        monkeypatch.setenv("XDG_DATA_HOME", str(xdg_data))

        result = CliRunner().invoke(app, ["doctor", "--agent", "fake", "--profile", "opencode"])
        assert result.exit_code == 0, result.output
        assert "DeepSeek-V4.1-Flash" in result.output
        assert "sk-opencode-test-key-123456" not in result.output
