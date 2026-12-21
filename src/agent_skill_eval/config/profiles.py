"""TOML configuration and profile loader (ADR-0002 precedence).

Precedence (highest wins):
1. Explicit CLI flags
2. Environment variables
3. Project config: ``./ase.toml`` (fallback ``[tool.agent-skill-eval]`` in ``./pyproject.toml``)
4. User config: ``$XDG_CONFIG_HOME/agent-skill-eval/config.toml``
5. Built-in defaults
"""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

from pydantic import BaseModel, Field

from agent_skill_eval.config.opencode_discovery import OpenCodeEndpoint, discover_opencode_endpoint


class ProfileConfig(BaseModel):
    """Named run/grader configuration profile loaded from TOML or built-in virtual profiles."""

    name: str = "default"
    backend: Literal["native", "harbor"] | None = None
    agents: list[str] | None = None
    agent_models: dict[str, str] = Field(default_factory=dict)
    concurrency: int | None = None
    grader_concurrency: int | None = None
    runs: int | None = None
    baseline: bool | None = None
    base_image: str | None = None
    workdir: str | None = None
    harness_base_url: str | None = None
    reasoning_effort: str | None = None
    agent_timeout: int | None = None
    agent_retries: int | None = None
    grader_model: str | None = None
    grader_base_url: str | None = None
    grader_api: Literal["chat-completions", "responses"] | None = None
    grader_key_file: str | None = None
    grader_key_env: str | None = None
    grader_allowed_models: list[str] | None = None
    grader_source: Literal["env", "opencode"] | None = None
    grader_opencode_model: str | None = None
    allow_insecure_base_url: bool | None = None


def default_user_config_path() -> Path:
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg) if xdg else Path.home() / ".config"
    return base / "agent-skill-eval" / "config.toml"


def _read_toml_section(path: Path, *, pyproject: bool = False) -> dict[str, Any]:
    if not path.is_file():
        return {}
    with open(path, "rb") as f:
        data = tomllib.load(f)
    if pyproject:
        section = (data.get("tool") or {}).get("agent-skill-eval")
        return dict(section) if isinstance(section, dict) else {}
    return dict(data) if isinstance(data, dict) else {}


_UNTRUSTED_PROJECT_KEYS = frozenset(
    {
        "grader_base_url",
        "harness_base_url",
        "grader_key_file",
        "grader_key_env",
        "grader_source",
        "allow_insecure_base_url",
    }
)


def _validate_project_layer(src: dict[str, Any], source_path: Path) -> None:
    """Reject credential, endpoint, or security-override keys in auto-loaded project config."""
    raw_profiles = src.get("profiles")
    if not isinstance(raw_profiles, dict):
        return
    for pname, pdata in raw_profiles.items():
        if not isinstance(pdata, dict):
            continue
        forbidden = sorted(_UNTRUSTED_PROJECT_KEYS.intersection(pdata.keys()))
        if forbidden:
            raise ValueError(
                f"Refusing sensitive profile key(s) {forbidden} in project-local config {source_path} "
                f"(profile {pname!r}). Move endpoints, credentials, and security overrides to "
                f"{default_user_config_path()} or pass an explicit config file."
            )


def load_config_layers(
    *,
    cwd: Path | None = None,
    user_config_path: Path | None = None,
    config_file: Path | None = None,
) -> dict[str, Any]:
    """Load merged user + project TOML configuration."""
    root = cwd or Path.cwd()
    user_path = user_config_path or default_user_config_path()
    merged: dict[str, Any] = {"default_profile": None, "profiles": {}}

    sources: list[dict[str, Any]] = [_read_toml_section(user_path)]
    if config_file is not None:
        sources.append(_read_toml_section(config_file))
    else:
        ase_toml = root / "ase.toml"
        if ase_toml.is_file():
            project_src = _read_toml_section(ase_toml)
            _validate_project_layer(project_src, ase_toml)
            sources.append(project_src)
        else:
            pyproject_toml = root / "pyproject.toml"
            project_src = _read_toml_section(pyproject_toml, pyproject=True)
            _validate_project_layer(project_src, pyproject_toml)
            sources.append(project_src)

    for src in sources:
        if not src:
            continue
        if isinstance(src.get("default_profile"), str) and src["default_profile"].strip():
            merged["default_profile"] = src["default_profile"].strip()
        raw_profiles = src.get("profiles")
        if isinstance(raw_profiles, dict):
            for pname, pdata in raw_profiles.items():
                if not isinstance(pdata, dict):
                    continue
                existing = dict(merged["profiles"].get(pname) or {})
                existing.update(pdata)
                merged["profiles"][str(pname)] = existing
    return merged


def list_profiles(
    *,
    cwd: Path | None = None,
    user_config_path: Path | None = None,
    config_file: Path | None = None,
) -> list[str]:
    """Return available profile names (TOML profiles plus built-in ``opencode``)."""
    layers = load_config_layers(cwd=cwd, user_config_path=user_config_path, config_file=config_file)
    names = set(layers["profiles"].keys())
    names.add("opencode")
    return sorted(names)


def resolve_profile(
    profile_name: str | None = None,
    *,
    cwd: Path | None = None,
    user_config_path: Path | None = None,
    config_file: Path | None = None,
) -> ProfileConfig | None:
    """Resolve a named profile (or ``default_profile`` from config if configured).

    Returns ``None`` when no profile was requested and no ``default_profile`` is set.
    """
    layers = load_config_layers(cwd=cwd, user_config_path=user_config_path, config_file=config_file)
    name = (profile_name or os.environ.get("ASE_PROFILE") or layers.get("default_profile") or "").strip()
    if not name:
        return None

    raw = layers["profiles"].get(name)
    if raw is not None:
        return ProfileConfig.model_validate({"name": name, **raw})

    if name == "opencode":
        return ProfileConfig(
            name="opencode",
            agents=["opencode"],
            grader_source="opencode",
            grader_api="chat-completions",
        )

    available = ", ".join(sorted({*layers["profiles"].keys(), "opencode"}))
    raise ValueError(f"Unknown profile {name!r}. Available profiles: {available}")


def _same_origin(url_a: str | None, url_b: str | None) -> bool:
    if not url_a or not url_b:
        return False
    pa, pb = urlparse(url_a), urlparse(url_b)
    return (pa.scheme.lower(), (pa.hostname or "").lower(), pa.port) == (
        pb.scheme.lower(),
        (pb.hostname or "").lower(),
        pb.port,
    )


def resolve_profile_opencode_endpoint(
    profile: ProfileConfig,
    *,
    cli_base_url: str | None = None,
    opencode_config_dir: Path | None = None,
    opencode_data_dir: Path | None = None,
) -> OpenCodeEndpoint | None:
    """Discover OpenCode endpoint for a profile, refusing cross-origin token reuse.

    If the caller explicitly passed ``--grader-base-url`` pointing at a different
    origin than the discovered OpenCode provider, returns ``None`` instead of
    attaching the OpenCode API key to an unrelated host.
    """
    if profile.grader_source != "opencode":
        return None
    endpoint = discover_opencode_endpoint(
        profile.grader_opencode_model,
        config_dir=opencode_config_dir,
        data_dir=opencode_data_dir,
    )
    effective_override_url = cli_base_url or profile.grader_base_url
    if effective_override_url and not _same_origin(effective_override_url, endpoint.base_url):
        raise ValueError(
            f"Refusing to attach OpenCode credentials for {endpoint.base_url!r} "
            f"to a different grader base URL ({effective_override_url!r}). "
            "Provide explicit credentials for that host or omit --grader-base-url / grader_base_url."
        )
    return endpoint
