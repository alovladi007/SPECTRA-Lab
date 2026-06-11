"""Integration tests for the silent-refresh endpoint (POST /api/auth/refresh).

Exchanges a valid refresh token for a fresh access + refresh pair so the web
client can renew a 15-minute access token without bouncing the user to /login.
The endpoint re-validates the user against the DB and mints a FULL token pair
(sub/org/role/email), so the new access token works on protected endpoints.
"""

from __future__ import annotations

import base64
import json

import pytest

pytestmark = pytest.mark.integration


def _decode_claims(jwt_token: str) -> dict:
    """Decode a JWT payload without verifying (test-side inspection only)."""
    part = jwt_token.split(".")[1]
    part += "=" * (-len(part) % 4)
    return json.loads(base64.urlsafe_b64decode(part))


class TestAuthRefresh:
    def test_refresh_returns_full_token_pair(self, lims_client, engineer_token, engineer_user):
        """A valid refresh token yields a new pair whose access token carries
        the full sub/org/role/email claims."""
        resp = lims_client.post(
            "/api/auth/refresh",
            json={"refresh_token": engineer_token["refresh_token"]},
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["access_token"] and body["refresh_token"]
        assert body["token_type"] == "bearer"

        claims = _decode_claims(body["access_token"])
        assert claims["sub"] == str(engineer_user.id)
        assert claims["org"] == str(engineer_user.organization_id)
        assert claims["role"] == engineer_user.role.value
        assert claims["email"] == engineer_user.email

    def test_refreshed_token_authorizes_protected_endpoint(
        self, lims_client, auth_header, engineer_token
    ):
        """The freshly minted access token works on a protected route (/me)."""
        refreshed = lims_client.post(
            "/api/auth/refresh",
            json={"refresh_token": engineer_token["refresh_token"]},
        ).json()
        me = lims_client.get(
            "/api/auth/me",
            headers={"Authorization": f"Bearer {refreshed['access_token']}"},
        )
        assert me.status_code == 200, me.text

    def test_access_token_rejected_as_refresh(self, lims_client, engineer_token):
        """An access token (type=access) must not be accepted as a refresh token."""
        resp = lims_client.post(
            "/api/auth/refresh",
            json={"refresh_token": engineer_token["access_token"]},
        )
        assert resp.status_code == 401, resp.text

    def test_garbage_token_rejected(self, lims_client):
        resp = lims_client.post("/api/auth/refresh", json={"refresh_token": "not.a.jwt"})
        assert resp.status_code == 401, resp.text

    def test_missing_body_is_422(self, lims_client):
        """The refresh_token field is required."""
        resp = lims_client.post("/api/auth/refresh", json={})
        assert resp.status_code == 422, resp.text
