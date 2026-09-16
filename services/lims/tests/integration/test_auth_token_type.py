"""Refresh tokens must never authenticate a request (audit finding C2).

`get_current_user` originally checked only `sub`, so the 7-day refresh
token authenticated like an access token on every endpoint in all three
services — nullifying the 15-minute access window the revocation design
depends on. These tests pin the boundary.
"""

from __future__ import annotations

import pytest

from services.lims.tests.conftest import *  # noqa: F401,F403


@pytest.fixture(autouse=True)
def _reset_rate_limiter():
    from services.shared.middleware.rate_limit import limiter

    limiter.reset()
    yield


def _tokens(lims_client, email: str, password: str) -> dict:
    r = lims_client.post("/api/auth/login", data={"username": email, "password": password})
    assert r.status_code == 200
    return r.json()


def test_access_token_authenticates(lims_client, engineer_user):
    t = _tokens(lims_client, engineer_user.email, "eng123")
    r = lims_client.get("/api/auth/me", headers={"Authorization": f"Bearer {t['access_token']}"})
    assert r.status_code == 200


def test_refresh_token_is_rejected_on_protected_endpoint(lims_client, engineer_user):
    t = _tokens(lims_client, engineer_user.email, "eng123")
    r = lims_client.get("/api/auth/me", headers={"Authorization": f"Bearer {t['refresh_token']}"})
    assert r.status_code == 401


def test_refresh_token_is_rejected_on_data_endpoint(lims_client, engineer_user):
    t = _tokens(lims_client, engineer_user.email, "eng123")
    r = lims_client.get("/api/samples/", headers={"Authorization": f"Bearer {t['refresh_token']}"})
    assert r.status_code == 401


def test_refresh_endpoint_still_accepts_the_refresh_token(lims_client, engineer_user):
    """The fix must not break the one place a refresh token belongs."""
    t = _tokens(lims_client, engineer_user.email, "eng123")
    r = lims_client.post("/api/auth/refresh", json={"refresh_token": t["refresh_token"]})
    assert r.status_code == 200
    assert "access_token" in r.json()


def test_access_tokens_are_stamped_with_their_type(engineer_user):
    """Access tokens are now self-describing rather than 'whatever is left'."""
    import base64
    import json

    from services.shared.auth.jwt import create_token_pair

    pair = create_token_pair(
        user_id=str(engineer_user.id),
        org_id=str(engineer_user.organization_id),
        role=engineer_user.role.value,
        email=engineer_user.email,
    )
    for key, expected in (("access_token", "access"), ("refresh_token", "refresh")):
        body = pair[key].split(".")[1]
        claims = json.loads(base64.urlsafe_b64decode(body + "=="))
        assert claims["type"] == expected
