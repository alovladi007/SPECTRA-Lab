"""Shared config helpers — Phase 4.4.

`require_secret(name)` reads an env var that must be a real secret in
production and raises if a known-bad placeholder leaks past the dev
boundary. Keeps the dev ergonomics (pip install + run) but ensures
production deploys fail loud rather than silently using a default
secret nobody changed.

Usage:

    from services.shared.config import require_secret

    JWT_SECRET = require_secret("JWT_SECRET")

Behavior:

  - In any non-production environment (default), reads the env var
    or falls back to a recognizable placeholder. The placeholder is
    a documented value that includes the word "PLACEHOLDER" so it's
    obvious in logs / DB rows / signed JWT bodies if it slips out.

  - In production (ENVIRONMENT=production), the env var is required.
    If unset OR if it equals any known dev/placeholder value, this
    raises RuntimeError at module-import time so the service never
    starts.
"""

from __future__ import annotations

import os
from typing import Optional

# Sentinel values we explicitly reject in production. Any time a
# secret env var is unset and we're in production, OR the value is
# one of these known-bad strings, the service must refuse to start.
KNOWN_BAD_SECRETS = frozenset(
    {
        "dev-secret-change-in-production",
        # process_control's historical local default (note the extra "key-");
        # rejected so a prod deploy can never fall back to a public string.
        "dev-secret-key-change-in-production",
        "spectra123",
        "admin",
        "spectra",
        "minioadmin",
        "spectra-grafana-local-dev-password-change-me",
        "spectra-local-dev-password-change-me",
        "spectra-minio-local-dev-password-change-me",
        "local-dev-jwt-secret-replace-with-openssl-rand-base64-48",
        "test",
        "",
    }
)


def is_production() -> bool:
    """Returns True when ENVIRONMENT=production. Anything else
    (development, staging, test, unset) is treated as non-production."""
    return os.getenv("ENVIRONMENT", "development").lower() == "production"


def require_secret(name: str, dev_fallback: Optional[str] = None) -> str:
    """Read a required secret from the environment.

    Args:
        name: env var name (e.g. "JWT_SECRET").
        dev_fallback: value to use in non-production when the env var
            is unset. The fallback is intentionally recognizable —
            it embeds "DEV_PLACEHOLDER_<NAME>" so it shows up in
            logs / DB rows / signed JWT bodies if it ever leaks.

    Returns:
        The resolved secret string.

    Raises:
        RuntimeError when ENVIRONMENT=production and the env var is
        unset, empty, or contains a known-bad placeholder.
    """
    raw = os.getenv(name, "")

    if not raw:
        if is_production():
            raise RuntimeError(
                f"Required secret '{name}' is unset in production. "
                "Set it via your secrets manager (Sealed Secrets / "
                "External Secrets Operator / Vault — see "
                "docs/deployment/SECRETS.md)."
            )
        return dev_fallback or f"DEV_PLACEHOLDER_{name}_replace_in_prod"

    if raw in KNOWN_BAD_SECRETS:
        if is_production():
            raise RuntimeError(
                f"Secret '{name}' has a known-bad placeholder value "
                f"({raw!r}). Rotate via your secrets manager before "
                "deploying. See docs/deployment/SECRETS.md."
            )
        # Allow the bad value in dev; the dev experience would be
        # broken if we forced rotation just to run pytest locally.

    return raw
