"""Session ledger + email-change flows (Phase 7c).

Sessions: login writes a ledger row; refresh rotates it; logout removes
it; DELETE /sessions/{id} revokes the refresh jti for real (the revoked
token can no longer refresh). Email change: password-gated, two-step,
token-confirmed; login flips to the new address only after confirmation.
"""

from __future__ import annotations

import pytest

from services.lims.tests.conftest import *  # noqa: F401,F403
from services.shared.db.models import PasswordResetToken, User, UserSession


@pytest.fixture(autouse=True)
def _fresh_revocation_store():
    from services.shared.auth import revocation

    revocation.reset_store_for_tests()
    yield
    revocation.reset_store_for_tests()


def _login(client, email="engineer@acme.com", password="eng123"):
    r = client.post("/api/auth/login", data={"username": email, "password": password})
    assert r.status_code == 200, r.text
    return r.json()


def _bearer(pair):
    return {"Authorization": f"Bearer {pair['access_token']}"}


# ---------------------------------------------------------------- sessions


def test_login_creates_session_row(lims_client, db_session, engineer_user):
    _login(lims_client)
    rows = db_session.query(UserSession).filter(UserSession.user_id == engineer_user.id).all()
    assert len(rows) == 1
    assert rows[0].refresh_jti


def test_sessions_list_shows_own_sessions(lims_client, engineer_user):
    pair = _login(lims_client)
    r = lims_client.get("/api/auth/sessions", headers=_bearer(pair))
    assert r.status_code == 200
    sessions = r.json()
    assert len(sessions) == 1
    assert sessions[0]["user_agent"] is not None or sessions[0]["user_agent"] is None  # shape
    assert "id" in sessions[0] and "expires_at" in sessions[0]


def test_refresh_rotates_session_row(lims_client, db_session, engineer_user):
    pair = _login(lims_client)
    old_jti_rows = {r.refresh_jti for r in db_session.query(UserSession).all()}
    r = lims_client.post("/api/auth/refresh", json={"refresh_token": pair["refresh_token"]})
    assert r.status_code == 200
    db_session.expire_all()
    new_rows = db_session.query(UserSession).filter(UserSession.user_id == engineer_user.id).all()
    assert len(new_rows) == 1  # rotated, not accumulated
    assert new_rows[0].refresh_jti not in old_jti_rows


def test_logout_removes_session_row(lims_client, db_session, engineer_user):
    pair = _login(lims_client)
    r = lims_client.post(
        "/api/auth/logout",
        json={"refresh_token": pair["refresh_token"]},
        headers=_bearer(pair),
    )
    assert r.status_code == 204
    db_session.expire_all()
    assert (
        db_session.query(UserSession).filter(UserSession.user_id == engineer_user.id).count() == 0
    )


def test_revoke_session_kills_refresh(lims_client, db_session, engineer_user):
    pair = _login(lims_client)
    sessions = lims_client.get("/api/auth/sessions", headers=_bearer(pair)).json()
    sid = sessions[0]["id"]
    r = lims_client.delete(f"/api/auth/sessions/{sid}", headers=_bearer(pair))
    assert r.status_code == 204
    # The revoked session's refresh token is dead for real.
    r = lims_client.post("/api/auth/refresh", json={"refresh_token": pair["refresh_token"]})
    assert r.status_code == 401


def test_cannot_revoke_other_users_session(lims_client, db_session, engineer_user, viewer_user):
    _login(lims_client)  # engineer session
    eng_sid = str(db_session.query(UserSession).first().id)
    viewer_pair = _login(lims_client, "viewer@acme.com", "view123")
    r = lims_client.delete(f"/api/auth/sessions/{eng_sid}", headers=_bearer(viewer_pair))
    assert r.status_code == 404


# ---------------------------------------------------------------- email change


def test_change_email_full_round_trip(lims_client, db_session, engineer_user):
    pair = _login(lims_client)
    r = lims_client.post(
        "/api/auth/change-email",
        json={"new_email": "engineer-new@acme.com", "current_password": "eng123"},
        headers=_bearer(pair),
    )
    assert r.status_code == 204

    # Pending, not applied.
    db_session.expire_all()
    user = db_session.query(User).filter(User.id == engineer_user.id).one()
    assert user.email == "engineer@acme.com"
    assert user.extra_metadata.get("pending_email") == "engineer-new@acme.com"

    # Confirm with a token minted the same way the endpoint does it.
    from services.lims.app.api.auth import issue_password_token

    raw = issue_password_token(db_session, user, purpose="email_change")
    db_session.commit()
    r = lims_client.post("/api/auth/confirm-email", json={"token": raw})
    assert r.status_code == 204

    db_session.expire_all()
    user = db_session.query(User).filter(User.id == engineer_user.id).one()
    assert user.email == "engineer-new@acme.com"
    assert "pending_email" not in (user.extra_metadata or {})

    # Old email can no longer log in; new one can.
    r = lims_client.post(
        "/api/auth/login", data={"username": "engineer@acme.com", "password": "eng123"}
    )
    assert r.status_code == 401
    r = lims_client.post(
        "/api/auth/login", data={"username": "engineer-new@acme.com", "password": "eng123"}
    )
    assert r.status_code == 200


def test_change_email_wrong_password_403(lims_client, engineer_user):
    pair = _login(lims_client)
    r = lims_client.post(
        "/api/auth/change-email",
        json={"new_email": "x@acme.com", "current_password": "wrong"},
        headers=_bearer(pair),
    )
    assert r.status_code == 403


def test_change_email_taken_409(lims_client, engineer_user, viewer_user):
    pair = _login(lims_client)
    r = lims_client.post(
        "/api/auth/change-email",
        json={"new_email": viewer_user.email, "current_password": "eng123"},
        headers=_bearer(pair),
    )
    assert r.status_code == 409


def test_confirm_email_garbage_token_400(lims_client, engineer_user):
    r = lims_client.post("/api/auth/confirm-email", json={"token": "nope"})
    assert r.status_code == 400


def test_reset_token_cannot_confirm_email(lims_client, db_session, engineer_user):
    """Purpose separation: a password-RESET token must not flip emails."""
    from services.lims.app.api.auth import issue_password_token

    user = db_session.query(User).filter(User.id == engineer_user.id).one()
    meta = dict(user.extra_metadata or {})
    meta["pending_email"] = "sneaky@acme.com"
    user.extra_metadata = meta
    raw = issue_password_token(db_session, user, purpose="reset")
    db_session.commit()
    r = lims_client.post("/api/auth/confirm-email", json={"token": raw})
    assert r.status_code == 400
