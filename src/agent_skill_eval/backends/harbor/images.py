"""Shared cached Docker base images for fast Harbor task execution.

Building ``apt-get`` and ``pip install`` inside every exported task container
wastes minutes per suite. This module builds deterministic content-hashed local
base images once (``ase-env:<hash>`` and ``ase-verifier:<hash>``) so per-task
Dockerfiles only copy fixtures/tests and run ``git init``.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import shutil
import tempfile
from pathlib import Path

from agent_skill_eval.harbor.taskgen import _BASE_PACKAGES, VERIFIER_PYDANTIC_VERSION, VERIFIER_PYTEST_VERSION
from agent_skill_eval.infra.subprocess import (
    DEFAULT_HARBOR_JOB_TIMEOUT,
    DEFAULT_LOCAL_CMD_TIMEOUT,
    run_cmd,
)

logger = logging.getLogger(__name__)

_ENV_IMAGE_SCHEMA = "ase-env-v2"
_VERIFIER_IMAGE_SCHEMA = "ase-verifier-v2"
_IMAGE_RE = re.compile(r"[A-Za-z0-9._:/@+-]+")
_URL_USERINFO_RE = re.compile(r"://[^/@\s]+@")


def validate_docker_image(image: str, *, label: str = "base_image") -> str:
    """Validate a Docker image reference against Dockerfile instruction injection."""
    if not image or image.startswith("-") or not _IMAGE_RE.fullmatch(image):
        raise ValueError(f"Invalid {label}: {image!r}")
    return image


def render_shared_env_base_dockerfile(base_image: str) -> str:
    """Dockerfile for the shared cached environment base image."""
    validate_docker_image(base_image)
    return (
        "\n".join(
            [
                f"FROM {base_image}",
                "",
                "RUN if command -v apt-get >/dev/null 2>&1; then \\",
                f"      apt-get update && apt-get install -y --no-install-recommends {_BASE_PACKAGES} \\",
                "      && rm -rf /var/lib/apt/lists/*; \\",
                "    elif command -v apk >/dev/null 2>&1; then \\",
                f"      apk add --no-cache {_BASE_PACKAGES}; \\",
                "    fi \\",
                "    && git config --system safe.directory '*' \\",
                (
                    "    && if command -v pip >/dev/null 2>&1; then "
                    f"pip install --no-cache-dir pytest=={VERIFIER_PYTEST_VERSION}; fi"
                ),
                "",
            ]
        )
        + "\n"
    )


def render_shared_verifier_base_dockerfile(
    base_image: str = "python:3.12-slim",
    pydantic_version: str = VERIFIER_PYDANTIC_VERSION,
    pytest_version: str = VERIFIER_PYTEST_VERSION,
) -> str:
    """Dockerfile for the shared cached verifier base image."""
    validate_docker_image(base_image, label="verifier_base_image")
    return (
        "\n".join(
            [
                f"FROM {base_image}",
                "",
                "RUN if command -v apt-get >/dev/null 2>&1; then \\",
                f"      apt-get update && apt-get install -y --no-install-recommends {_BASE_PACKAGES} \\",
                "      && rm -rf /var/lib/apt/lists/*; \\",
                "    elif command -v apk >/dev/null 2>&1; then \\",
                f"      apk add --no-cache {_BASE_PACKAGES}; \\",
                "    fi \\",
                "    && git config --system safe.directory '*'",
                "",
                f"RUN pip install --no-cache-dir pydantic=={pydantic_version} pytest=={pytest_version}",
                "",
            ]
        )
        + "\n"
    )


def env_image_tag(base_image: str) -> str:
    """Deterministic local tag for the shared environment base image."""
    dockerfile = render_shared_env_base_dockerfile(base_image)
    digest = hashlib.sha256(f"{_ENV_IMAGE_SCHEMA}\n{dockerfile}".encode()).hexdigest()[:12]
    return f"ase-env:{digest}"


def verifier_image_tag(
    base_image: str = "python:3.12-slim",
    pydantic_version: str = VERIFIER_PYDANTIC_VERSION,
    pytest_version: str = VERIFIER_PYTEST_VERSION,
) -> str:
    """Deterministic local tag for the shared verifier base image."""
    dockerfile = render_shared_verifier_base_dockerfile(
        base_image=base_image,
        pydantic_version=pydantic_version,
        pytest_version=pytest_version,
    )
    digest = hashlib.sha256(f"{_VERIFIER_IMAGE_SCHEMA}\n{dockerfile}".encode()).hexdigest()[:12]
    return f"ase-verifier:{digest}"


def _image_exists(docker_bin: str, tag: str) -> bool:
    result = run_cmd(
        [docker_bin, "image", "inspect", tag],
        timeout=DEFAULT_LOCAL_CMD_TIMEOUT,
        capture_output=True,
        check=False,
    )
    return result.returncode == 0


_PROXY_BUILD_ARGS = ("http_proxy", "https_proxy", "no_proxy", "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY")


def _proxy_build_args() -> list[str]:
    args: list[str] = []
    for key in _PROXY_BUILD_ARGS:
        if os.environ.get(key):
            # Pass key name only so Docker reads the value from the child environment
            # without exposing proxy credentials in process argv (/proc/<pid>/cmdline).
            args.extend(["--build-arg", key])
    return args


def _redact_url_userinfo(text: str) -> str:
    return _URL_USERINFO_RE.sub("://[REDACTED]@", text)


def _build_image(docker_bin: str, tag: str, dockerfile_text: str) -> bool:
    with tempfile.TemporaryDirectory(prefix="ase-image-build-") as tmp:
        dockerfile_path = Path(tmp) / "Dockerfile"
        dockerfile_path.write_text(dockerfile_text, encoding="utf-8")
        result = run_cmd(
            [docker_bin, "build", *_proxy_build_args(), "-t", tag, "-f", str(dockerfile_path), tmp],
            timeout=DEFAULT_HARBOR_JOB_TIMEOUT,
            capture_output=True,
            check=False,
        )
    if result.returncode != 0:
        err_output = result.stderr or result.stdout or ""
        err_text = err_output.decode("utf-8", errors="replace") if isinstance(err_output, bytes) else str(err_output)
        logger.warning(
            "Failed to build cached image %s (exit %s): %s",
            tag,
            result.returncode,
            _redact_url_userinfo(err_text.strip()[-400:]),
        )
        return False
    return True


def ensure_cached_images(
    base_image: str,
    *,
    docker_bin: str | None = None,
    verifier_base_image: str = "python:3.12-slim",
) -> tuple[str | None, str | None]:
    """Ensure shared cached env and verifier base images exist locally.

    Returns ``(env_tag, verifier_tag)``. If Docker is unavailable or a build
    fails, returns ``(None, None)`` for the unavailable image so callers fall
    back gracefully to self-contained per-task Dockerfiles.
    """
    validate_docker_image(base_image)
    validate_docker_image(verifier_base_image, label="verifier_base_image")
    if os.environ.get("ASE_DISABLE_IMAGE_CACHE") == "1":
        return None, None
    resolved_docker = docker_bin or shutil.which("docker")
    if not resolved_docker:
        logger.debug("Docker CLI not found; skipping shared base image cache.")
        return None, None

    e_tag = env_image_tag(base_image)
    v_tag = verifier_image_tag(base_image=verifier_base_image)

    env_ok = _image_exists(resolved_docker, e_tag) or _build_image(
        resolved_docker, e_tag, render_shared_env_base_dockerfile(base_image)
    )
    verifier_ok = _image_exists(resolved_docker, v_tag) or _build_image(
        resolved_docker,
        v_tag,
        render_shared_verifier_base_dockerfile(base_image=verifier_base_image),
    )
    return (e_tag if env_ok else None), (v_tag if verifier_ok else None)
