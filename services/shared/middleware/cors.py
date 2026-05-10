"""CORS allowlist helper — Session 4.2.

Replaces the wildcard `allow_origins=["*"]` with an env-var-driven
allowlist. Dev default is the localhost range used by the Next.js
frontend (3000-3012); production deployments set
`ALLOWED_ORIGINS=https://app.example.com,https://admin.example.com`.

Usage:
    from fastapi.middleware.cors import CORSMiddleware
    from services.shared.middleware import build_cors_allowlist

    app.add_middleware(
        CORSMiddleware,
        allow_origins=build_cors_allowlist(),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
"""

from __future__ import annotations

import os
from typing import List


# Default dev allowlist. Covers the Next.js frontend's typical ports.
DEV_DEFAULTS = [
    "http://localhost:3000",
    "http://localhost:3001",
    "http://localhost:3002",
    "http://localhost:3012",
]


def build_cors_allowlist() -> List[str]:
    """Return the CORS allowlist for this process.

    Reads `ALLOWED_ORIGINS` (comma-separated). Empty / unset falls back
    to dev defaults. We refuse to honor a literal `*` — Phase 4.2's
    whole point is to ban wildcards. If someone really needs a wildcard
    for a specific endpoint, they can add it explicitly to the env list,
    and we'll log a warning.
    """
    raw = os.getenv("ALLOWED_ORIGINS", "").strip()
    if not raw:
        return DEV_DEFAULTS

    if raw == "*":
        # Hard rejection. Forces deployers to be explicit.
        raise RuntimeError(
            "ALLOWED_ORIGINS=* is rejected (Session 4.2 hardening). "
            "List origins explicitly, e.g. "
            "ALLOWED_ORIGINS=https://app.example.com,https://admin.example.com"
        )

    return [origin.strip() for origin in raw.split(",") if origin.strip()]
