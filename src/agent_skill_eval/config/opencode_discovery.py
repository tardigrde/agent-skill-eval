"""Generic OpenCode provider and credential discovery.

Reads standard OpenCode XDG paths (``$XDG_CONFIG_HOME/opencode/opencode.jsonc``
and ``$XDG_DATA_HOME/opencode/{opencode.db,auth.json}``) and returns a single
validated ``OpenCodeEndpoint`` tuple. Never mutates ``os.environ`` and always
registers discovered keys with ``redaction.register_runtime_secret``.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agent_skill_eval.redaction import register_runtime_secret

_TRAILING_COMMA_RE = re.compile(r",(\s*[}\]])")


@dataclass(frozen=True)
class OpenCodeEndpoint:
    """Validated provider endpoint + credential tuple discovered from OpenCode."""

    provider_id: str
    model_id: str
    full_model: str
    base_url: str
    api_shape: str
    api_key: str = field(repr=False)
    source: str


def default_opencode_config_dir() -> Path:
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg) if xdg else Path.home() / ".config"
    return base / "opencode"


def default_opencode_data_dir() -> Path:
    xdg = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg) if xdg else Path.home() / ".local" / "share"
    return base / "opencode"


def strip_jsonc(text: str) -> str:
    """Strip ``//`` and ``/* ... */`` comments and trailing commas from JSONC.

    Preserves comment-like sequences inside quoted strings (such as URLs).
    """
    out: list[str] = []
    i = 0
    n = len(text)
    in_string = False
    escape = False
    while i < n:
        ch = text[i]
        if in_string:
            out.append(ch)
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            i += 1
            continue

        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
            continue

        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            i += 2
            while i < n and text[i] not in ("\n", "\r"):
                i += 1
            continue

        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            i += 2
            while i + 1 < n and not (text[i] == "*" and text[i + 1] == "/"):
                i += 1
            i += 2
            continue

        out.append(ch)
        i += 1

    cleaned = "".join(out)
    # Iteratively strip trailing commas in nested arrays/objects.
    prev = None
    while prev != cleaned:
        prev = cleaned
        cleaned = _TRAILING_COMMA_RE.sub(r"\1", cleaned)
    return cleaned


def _load_opencode_config(config_dir: Path) -> tuple[dict[str, Any], Path]:
    for filename in ("opencode.jsonc", "opencode.json"):
        path = config_dir / filename
        if path.is_file():
            raw = path.read_text(encoding="utf-8")
            try:
                data = json.loads(strip_jsonc(raw))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Failed to parse OpenCode config at {path}: {exc}") from exc
            if not isinstance(data, dict):
                raise ValueError(f"OpenCode config at {path} must be a JSON object")
            return data, path
    raise FileNotFoundError(f"No opencode.jsonc or opencode.json found in {config_dir}")


def _providers_map(config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    raw = config.get("providers") or config.get("provider") or {}
    if not isinstance(raw, dict):
        return {}
    return {str(k): v for k, v in raw.items() if isinstance(v, dict)}


def _extract_base_url(provider_cfg: dict[str, Any]) -> str:
    for container_key in ("settings", "options"):
        container = provider_cfg.get(container_key)
        if isinstance(container, dict):
            for key in ("baseURL", "base_url", "url"):
                val = container.get(key)
                if isinstance(val, str) and val.strip():
                    return val.strip().rstrip("/")
    for key in ("baseURL", "base_url", "api"):
        val = provider_cfg.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip().rstrip("/")
    return ""


def _validate_openai_compatible_package(provider_id: str, provider_cfg: dict[str, Any]) -> str:
    pkg = str(provider_cfg.get("package") or provider_cfg.get("npm") or "").strip().lower()
    if not pkg:
        # Assume OpenAI-compatible when an explicit baseURL is provided without a package field.
        return "chat-completions"
    if "openai" in pkg:
        return "chat-completions"
    raise ValueError(
        f"OpenCode provider {provider_id!r} uses package {pkg!r}, which is not an OpenAI-compatible SDK; "
        "refusing to guess API shape."
    )


def _lookup_key_from_env(provider_cfg: dict[str, Any]) -> tuple[str | None, str | None]:
    env_names = provider_cfg.get("env")
    if isinstance(env_names, list):
        for name in env_names:
            if isinstance(name, str) and name.strip():
                val = os.environ.get(name.strip(), "").strip()
                if val:
                    return val, f"env:{name.strip()}"
    return None, None


def _lookup_key_from_db(data_dir: Path, provider_id: str) -> tuple[str | None, str | None]:
    db_path = data_dir / "opencode.db"
    if not db_path.is_file():
        return None, None
    try:
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    except sqlite3.Error:
        return None, None
    try:
        rows = con.execute(
            "SELECT value, active FROM credential WHERE integration_id = ? "
            "ORDER BY COALESCE(active, 1) DESC, time_updated DESC",
            (provider_id,),
        ).fetchall()
    except sqlite3.Error:
        return None, None
    finally:
        con.close()

    saw_oauth = False
    for raw_value, active in rows:
        if active == 0:
            continue
        if not isinstance(raw_value, str):
            continue
        try:
            parsed = json.loads(raw_value)
        except json.JSONDecodeError:
            continue
        if not isinstance(parsed, dict):
            continue
        cred_type = str(parsed.get("type") or "").lower()
        if cred_type == "oauth":
            saw_oauth = True
            continue
        if cred_type in {"key", "api"}:
            key = str(parsed.get("key") or "").strip()
            if key:
                return key, f"opencode.db:{provider_id}"

    if saw_oauth:
        raise ValueError(
            f"OpenCode credential for provider {provider_id!r} in {db_path} uses OAuth, "
            "which cannot be reused as a static OpenAI API key."
        )
    return None, None


def _lookup_key_from_auth_json(data_dir: Path, provider_id: str) -> tuple[str | None, str | None]:
    auth_path = data_dir / "auth.json"
    if not auth_path.is_file():
        return None, None
    try:
        data = json.loads(auth_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None, None
    if not isinstance(data, dict):
        return None, None
    entry = data.get(provider_id)
    if not isinstance(entry, dict):
        return None, None
    cred_type = str(entry.get("type") or "").lower()
    if cred_type == "oauth":
        raise ValueError(
            f"OpenCode auth.json entry for provider {provider_id!r} uses OAuth, "
            "which cannot be reused as a static OpenAI API key."
        )
    if cred_type in {"api", "key"}:
        key = str(entry.get("key") or "").strip()
        if key:
            return key, f"auth.json:{provider_id}"
    return None, None


def list_opencode_providers(*, config_dir: Path | None = None) -> list[dict[str, Any]]:
    """Return non-secret provider metadata from OpenCode config (safe for diagnostics)."""
    cfg_dir = config_dir or default_opencode_config_dir()
    config, cfg_path = _load_opencode_config(cfg_dir)
    providers = _providers_map(config)
    out: list[dict[str, Any]] = []
    for pid, pcfg in sorted(providers.items()):
        models = pcfg.get("models")
        model_ids = sorted(models.keys()) if isinstance(models, dict) else []
        out.append(
            {
                "provider_id": pid,
                "name": str(pcfg.get("name") or pid),
                "package": str(pcfg.get("package") or pcfg.get("npm") or ""),
                "base_url": _extract_base_url(pcfg),
                "models": model_ids,
                "config_path": str(cfg_path),
            }
        )
    return out


def discover_opencode_endpoint(
    provider_or_model: str | None = None,
    *,
    config_dir: Path | None = None,
    data_dir: Path | None = None,
) -> OpenCodeEndpoint:
    """Resolve one validated ``(provider, model, base_url, api_shape, api_key)`` tuple.

    ``provider_or_model`` may be:
    - ``None``: uses OpenCode's top-level default ``"model"`` (``"provider/model"``).
    - ``"provider/model"``: uses the explicit provider and model.
    - ``"provider"``: uses the provider and its first configured model (or default model if matching).
    """
    cfg_dir = config_dir or default_opencode_config_dir()
    d_dir = data_dir or default_opencode_data_dir()
    config, cfg_path = _load_opencode_config(cfg_dir)
    providers = _providers_map(config)
    if not providers:
        raise ValueError(f"No providers configured in OpenCode config {cfg_path}")

    default_model_str = str(config.get("model") or "").strip()
    target = (provider_or_model or default_model_str).strip()
    if not target:
        raise ValueError(f"OpenCode config {cfg_path} has no default 'model' and no provider/model was specified.")

    if "/" in target:
        provider_id, model_id = target.split("/", 1)
    else:
        provider_id = target
        if default_model_str.startswith(f"{provider_id}/"):
            model_id = default_model_str.split("/", 1)[1]
        else:
            models = providers.get(provider_id, {}).get("models")
            model_id = next(iter(models), "") if isinstance(models, dict) else ""

    if provider_id not in providers:
        available = ", ".join(sorted(providers))
        raise ValueError(f"OpenCode provider {provider_id!r} not found in {cfg_path} (available: {available})")
    if not model_id:
        raise ValueError(f"Could not determine a model id for OpenCode provider {provider_id!r}")

    provider_cfg = providers[provider_id]
    api_shape = _validate_openai_compatible_package(provider_id, provider_cfg)
    base_url = _extract_base_url(provider_cfg)
    if not base_url:
        raise ValueError(f"OpenCode provider {provider_id!r} in {cfg_path} has no baseURL configured")

    api_key: str | None = None
    source: str | None = None
    for lookup in (
        lambda: _lookup_key_from_env(provider_cfg),
        lambda: _lookup_key_from_db(d_dir, provider_id),
        lambda: _lookup_key_from_auth_json(d_dir, provider_id),
    ):
        api_key, source = lookup()
        if api_key:
            break

    if not api_key or not source:
        raise ValueError(
            f"No API key found for OpenCode provider {provider_id!r} "
            f"(checked provider env vars, {d_dir / 'opencode.db'}, and {d_dir / 'auth.json'})"
        )

    register_runtime_secret(api_key)
    return OpenCodeEndpoint(
        provider_id=provider_id,
        model_id=model_id,
        full_model=f"{provider_id}/{model_id}",
        base_url=base_url,
        api_shape=api_shape,
        api_key=api_key,
        source=source,
    )
