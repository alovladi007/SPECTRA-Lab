"""Password reset + change-password flows (Phase 7 — account lifecycle).

Covers the full token lifecycle (request → email link → set new password →
login with it), the misuse space (reuse, expiry, garbage tokens, weak
passwords), enumeration safety, and the authed change-password path.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from sqlalchemy.orm import Session

import pytest

from services.lims.tests.conftest import *  # noqa: F401,F403
from services.shared.db.models import PasswordResetToken, User

NEW_PW = "brand-new-password-42"


@pytest.fixture(autouse=True)
def _reset_rate_limiter():
    """forgot/reset share the 5/min login tier; this suite makes more than
    five calls per minute by design. Reset the in-memory bucket per test —
    the limit itself stays enforced in production."""
    from services.shared.middleware.rate_limit import limiter

    limiter.reset()
    yield


def _request_reset(lims_client, email: str) -> None:
    r = lims_client.post("/api/auth/forgot-password", json={"email": email})
    assert r.status_code == 204


def _mint_token_via_api(lims_client, db_session: Session, user: User) -> str:
    """Mint a token through the same issuing helper the endpoints use.

    The raw token only exists inside the emailed link (the DB stores its
    one-way hash), so tests get it from issue_password_token directly;
    the endpoint's own row-creation behavior is asserted separately."""
    from services.lims.app.api.auth import issue_password_token

    raw = issue_password_token(db_session, user, purpose="reset")
    db_session.commit()
    return raw


def test_forgot_password_always_204_and_no_enumeration(lims_client, engineer_user):
    # Real user and nonexistent user are indistinguishable.
    r1 = lims_client.post("/api/auth/forgot-password", json={"email": engineer_user.email})
    r2 = lims_client.post("/api/auth/forgot-password", json={"email": "ghost@nowhere.example"})
    assert r1.status_code == r2.status_code == 204
    assert r1.content == r2.content


def test_forgot_password_creates_token_row(lims_client, db_session, engineer_user):
    _request_reset(lims_client, engineer_user.email)
    rows = (
        db_session.query(PasswordResetToken)
        .filter(PasswordResetToken.user_id == engineer_user.id)
        .all()
    )
    assert len(rows) == 1
    assert rows[0].purpose == "reset"
    assert rows[0].used_at is None
    # Stored value is a 64-hex sha256, not the raw token.
    assert len(rows[0].token_hash) == 64


def test_forgot_password_no_token_for_unknown_email(lims_client, db_session, engineer_user):
    _request_reset(lims_client, "ghost@nowhere.example")
    assert db_session.query(PasswordResetToken).count() == 0


def test_reset_password_full_round_trip(lims_client, db_session, engineer_user):
    raw = _mint_token_via_api(lims_client, db_session, engineer_user)

    r = lims_client.post("/api/auth/reset-password", json={"token": raw, "new_password": NEW_PW})
    assert r.status_code == 204

    # Old password dead, new password lives.
    r_old = lims_client.post(
        "/api/auth/login", data={"username": engineer_user.email, "password": "eng123"}
    )
    assert r_old.status_code == 401
    r_new = lims_client.post(
        "/api/auth/login", data={"username": engineer_user.email, "password": NEW_PW}
    )
    assert r_new.status_code == 200
    assert "access_token" in r_new.json()


def test_reset_token_single_use(lims_client, db_session, engineer_user):
    raw = _mint_token_via_api(lims_client, db_session, engineer_user)
    assert (
        lims_client.post(
            "/api/auth/reset-password", json={"token": raw, "new_password": NEW_PW}
        ).status_code
        == 204
    )
    r = lims_client.post(
        "/api/auth/reset-password", json={"token": raw, "new_password": "another-long-pw-1"}
    )
    assert r.status_code == 400


def test_reset_token_expired(lims_client, db_session, engineer_user):
    raw = _mint_token_via_api(lims_client, db_session, engineer_user)
    row = db_session.query(PasswordResetToken).one()
    row.expires_at = datetime.now(timezone.utc) - timedelta(minutes=1)
    db_session.commit()
    r = lims_client.post("/api/auth/reset-password", json={"token": raw, "new_password": NEW_PW})
    assert r.status_code == 400


def test_reset_password_garbage_token(lims_client, engineer_user):
    r = lims_client.post(
        "/api/auth/reset-password",
        json={"token": "not-a-real-token", "new_password": NEW_PW},
    )
    assert r.status_code == 400


def test_reset_password_rejects_short_password(lims_client, db_session, engineer_user):
    raw = _mint_token_via_api(lims_client, db_session, engineer_user)
    r = lims_client.post("/api/auth/reset-password", json={"token": raw, "new_password": "short"})
    assert r.status_code == 422
    # Token NOT consumed by the failed attempt.
    assert db_session.query(PasswordResetToken).one().used_at is None


def test_change_password_round_trip(lims_client, engineer_user, engineer_token, auth_header):
    r = lims_client.post(
        "/api/auth/change-password",
        json={"current_password": "eng123", "new_password": NEW_PW},
        headers=auth_header(engineer_token),
    )
    assert r.status_code == 204
    assert (
        lims_client.post(
            "/api/auth/login", data={"username": engineer_user.email, "password": NEW_PW}
        ).status_code
        == 200
    )


def test_change_password_wrong_current(lims_client, engineer_token, auth_header):
    r = lims_client.post(
        "/api/auth/change-password",
        json={"current_password": "wrong-password", "new_password": NEW_PW},
        headers=auth_header(engineer_token),
    )
    assert r.status_code == 403


def test_change_password_requires_auth(lims_client):
    r = lims_client.post(
        "/api/auth/change-password",
        json={"current_password": "x", "new_password": NEW_PW},
    )
    assert r.status_code in (401, 403)


def test_change_password_rejects_short(lims_client, engineer_token, auth_header):
    r = lims_client.post(
        "/api/auth/change-password",
        json={"current_password": "eng123", "new_password": "short"},
        headers=auth_header(engineer_token),
    )
    assert r.status_code == 422
