"""Integration tests for the password-login endpoint (POST /api/auth/login).

This is the platform's auth keystone: it authenticates against the shared
`users` table (bcrypt-hashed passwords) and issues the canonical token pair the
whole platform validates. #114 covers /api/auth/refresh but starts from a
pre-minted token fixture — nothing here exercised the actual login endpoint or
the full login → refresh → protected-call chain from real credentials. This
closes that gap.

Login is an OAuth2 password grant: form-encoded `username` (the email) +
`password`. The shared conftest seeds engineer@acme.com / eng123.
"""

from __future__ import annotations

import base64
import json

import pytest

pytestmark = pytest.mark.integration

EMAIL = "engineer@acme.com"
PASSWORD = "eng123"


def _decode_claims(jwt_token: str) -> dict:
    """Decode a JWT payload without verifying (test-side inspection only)."""
    part = jwt_token.split(".")[1]
    part += "=" * (-len(part) % 4)
    return json.loads(base64.urlsafe_b64decode(part))


def _login(client, username=EMAIL, password=PASSWORD):
    # OAuth2PasswordRequestForm → form-encoded, not JSON.
    return client.post(
        "/api/auth/login",
        data={"username": username, "password": password},
    )


class TestLoginSuccess:
    def test_login_returns_full_token_pair(self, lims_client, engineer_user):
        """Correct credentials yield an access+refresh pair whose access token
        carries the full sub/org/role/email claims."""
        resp = _login(lims_client)
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["access_token"] and body["refresh_token"]
        assert body["token_type"] == "bearer"

        claims = _decode_claims(body["access_token"])
        assert claims["sub"] == str(engineer_user.id)
        assert claims["org"] == str(engineer_user.organization_id)
        assert claims["role"] == engineer_user.role.value
        assert claims["email"] == engineer_user.email

    def test_access_token_authorizes_protected_endpoint(self, lims_client, engineer_user):
        """The access token from login works on a protected route (/me)."""
        token = _login(lims_client).json()["access_token"]
        me = lims_client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
        assert me.status_code == 200, me.text
        assert me.json()["email"] == engineer_user.email

    def test_full_login_refresh_chain(self, lims_client, engineer_user):
        """End-to-end: log in → refresh the returned refresh token → the new
        access token still authorizes a protected route. This is the silent-
        refresh flow driven from a real login (not a fixture token)."""
        login = _login(lims_client).json()
        refreshed = lims_client.post(
            "/api/auth/refresh",
            json={"refresh_token": login["refresh_token"]},
        )
        assert refreshed.status_code == 200, refreshed.text
        new_access = refreshed.json()["access_token"]

        me = lims_client.get("/api/auth/me", headers={"Authorization": f"Bearer {new_access}"})
        assert me.status_code == 200, me.text
        assert me.json()["email"] == engineer_user.email


class TestLoginFailure:
    def test_wrong_password_401(self, lims_client, engineer_user):
        resp = _login(lims_client, password="wrong-password")
        assert resp.status_code == 401, resp.text

    def test_unknown_user_401(self, lims_client):
        resp = _login(lims_client, username="nobody@nowhere.test", password="whatever")
        assert resp.status_code == 401, resp.text

    def test_missing_fields_422(self, lims_client):
        # OAuth2PasswordRequestForm requires username+password → 422 when absent.
        resp = lims_client.post("/api/auth/login", data={})
        assert resp.status_code == 422, resp.text

    def test_login_is_case_or_credential_strict(self, lims_client, engineer_user):
        """A right email with an empty password must not authenticate."""
        resp = _login(lims_client, password="")
        assert resp.status_code in (401, 422), resp.text
