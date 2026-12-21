"""Configuration profiles and generic OpenCode endpoint discovery."""

from agent_skill_eval.config.opencode_discovery import (
    OpenCodeEndpoint,
    default_opencode_config_dir,
    default_opencode_data_dir,
    discover_opencode_endpoint,
    list_opencode_providers,
    strip_jsonc,
)
from agent_skill_eval.config.profiles import (
    ProfileConfig,
    default_user_config_path,
    list_profiles,
    load_config_layers,
    resolve_profile,
    resolve_profile_opencode_endpoint,
)

__all__ = [
    "OpenCodeEndpoint",
    "ProfileConfig",
    "default_opencode_config_dir",
    "default_opencode_data_dir",
    "default_user_config_path",
    "discover_opencode_endpoint",
    "list_opencode_providers",
    "list_profiles",
    "load_config_layers",
    "resolve_profile",
    "resolve_profile_opencode_endpoint",
    "strip_jsonc",
]
