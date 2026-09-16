"""OIDC post-login redirect must be allowlisted (audit finding H1).

The callback appends BOTH tokens to the redirect URL's fragment, so an
unvalidated `redirect_to` handed an attacker a full token pair after an
otherwise legitimate SSO login.
"""

from __future__ import annotations

import pytest
from fastapi import HTTPException

from services.shared.auth.oidc_routes import validate_redirect

DEFAULT = "http://localhost:3012"


@pytest.mark.parametrize(
    "candidate",
    [
        "https://evil.tld",
        "https://evil.tld/steal",
        "//evil.tld",  # protocol-relative: browsers treat as absolute
        "http://localhost:3012.evil.tld",  # suffix confusion
        "javascript:alert(1)",
        "relative-but-not-a-path",
    ],
)
def test_hostile_redirects_are_rejected(candidate):
    with pytest.raises(HTTPException) as exc:
        validate_redirect(candidate, default=DEFAULT)
    assert exc.value.status_code == 400


@pytest.mark.parametrize(
    "candidate", ["/dashboard", "/", "/system/account", DEFAULT, DEFAULT + "/dashboard"]
)
def test_safe_redirects_are_allowed(candidate):
    assert validate_redirect(candidate, default=DEFAULT) == candidate


def test_empty_falls_back_to_default():
    assert validate_redirect(None, default=DEFAULT) == DEFAULT
    assert validate_redirect("", default=DEFAULT) == DEFAULT


def test_extra_origins_can_be_allowlisted_by_env(monkeypatch):
    monkeypatch.setenv("OIDC_ALLOWED_REDIRECT_ORIGINS", "https://lab.example.com")
    assert (
        validate_redirect("https://lab.example.com/dashboard", default=DEFAULT)
        == "https://lab.example.com/dashboard"
    )
