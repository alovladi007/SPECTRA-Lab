"""Integration tests: server-side token revocation (Phase 0.3b).

Every self-issued JWT now carries a ``jti``; the shared decode path rejects
blacklisted ids (services/shared/auth/revocation.py). Two flows create
revocations:

  - POST /api/auth/refresh — rotation revokes the OLD refresh token, closing
    the replay window a stateless rotation left open (a superseded refresh
    token used to stay valid for its full 7-day life).
  - POST /api/auth/logout — revokes the caller's access jti and (optionally)
    refresh jti, so logout is real rather than client-side-only.

The store is the in-process fallback here (no REDIS_URL in the unit env; the
CI integration job provides real Redis and exercises that path implicitly).
"""

from __future__ import annotations

import pytest

from services.shared.auth.revocation import reset_store_for_tests

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
def _fresh_revocation_store():
    """Isolate revocation state between tests (in-process store is global)."""
    reset_store_for_tests()
    yield
    reset_store_for_tests()


class TestRefreshRotationRevocation:
    def test_old_refresh_token_dies_on_rotation(self, lims_client, engineer_token):
        old_refresh = engineer_token["refresh_token"]

        # Rotate: exchange the refresh token for a fresh pair.
        first = lims_client.post("/api/auth/refresh", json={"refresh_token": old_refresh})
        assert first.status_code == 200, first.text
        new_pair = first.json()
        assert new_pair["access_token"] and new_pair["refresh_token"]
        assert new_pair["refresh_token"] != old_refresh

        # Replaying the OLD refresh token must now fail — it was revoked.
        replay = lims_client.post("/api/auth/refresh", json={"refresh_token": old_refresh})
        assert replay.status_code == 401, replay.text

        # The NEW pair works: its refresh token rotates again cleanly.
        second = lims_client.post(
            "/api/auth/refresh", json={"refresh_token": new_pair["refresh_token"]}
        )
        assert second.status_code == 200, second.text

    def test_new_access_token_authorizes(self, lims_client, auth_header, engineer_token):
        rotated = lims_client.post(
            "/api/auth/refresh", json={"refresh_token": engineer_token["refresh_token"]}
        ).json()
        resp = lims_client.get("/api/auth/me", headers=auth_header(rotated))
        assert resp.status_code == 200, resp.text


class TestLogoutRevocation:
    def test_logout_kills_access_and_refresh(self, lims_client, auth_header, engineer_token):
        # Sanity: the session works before logout.
        assert (
            lims_client.get("/api/auth/me", headers=auth_header(engineer_token)).status_code == 200
        )

        resp = lims_client.post(
            "/api/auth/logout",
            json={"refresh_token": engineer_token["refresh_token"]},
            headers=auth_header(engineer_token),
        )
        assert resp.status_code == 204, resp.text

        # The SAME access token is now rejected platform-wide...
        assert (
            lims_client.get("/api/auth/me", headers=auth_header(engineer_token)).status_code == 401
        )
        # ...and the refresh token can't resurrect the session.
        replay = lims_client.post(
            "/api/auth/refresh", json={"refresh_token": engineer_token["refresh_token"]}
        )
        assert replay.status_code == 401, replay.text

    def test_logout_without_refresh_token_still_kills_access(
        self, lims_client, auth_header, engineer_token
    ):
        resp = lims_client.post("/api/auth/logout", json={}, headers=auth_header(engineer_token))
        assert resp.status_code == 204, resp.text
        assert (
            lims_client.get("/api/auth/me", headers=auth_header(engineer_token)).status_code == 401
        )

    def test_logout_requires_auth(self, lims_client):
        resp = lims_client.post("/api/auth/logout", json={})
        assert resp.status_code == 401

    def test_other_sessions_unaffected(self, lims_client, auth_header, engineer_token, admin_token):
        """Revoking one user's session must not touch another's."""
        resp = lims_client.post(
            "/api/auth/logout",
            json={"refresh_token": engineer_token["refresh_token"]},
            headers=auth_header(engineer_token),
        )
        assert resp.status_code == 204
        # Admin's session still valid.
        assert lims_client.get("/api/auth/me", headers=auth_header(admin_token)).status_code == 200
