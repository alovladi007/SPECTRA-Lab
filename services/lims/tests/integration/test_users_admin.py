"""Admin user management + invite flow (Phase 7b — account lifecycle).

Covers the invite path end-to-end (create → token row → set password via
the shared reset endpoint → login), RBAC (non-admins 403), duplicate
emails, updates, and the self-protection rules.
"""

from __future__ import annotations

import pytest

from services.lims.tests.conftest import *  # noqa: F401,F403
from services.shared.db.models import PasswordResetToken, User

INVITE = {"email": "newhire@acme.com", "name": "New Hire", "role": "engineer"}


@pytest.fixture(autouse=True)
def _reset_rate_limiter():
    """The invite completion path posts to /api/auth/reset-password, which
    shares the 5/min login tier."""
    from services.shared.middleware.rate_limit import limiter

    limiter.reset()
    yield


def test_invite_creates_active_passwordless_user(
    lims_client, db_session, admin_user, admin_token, auth_header
):
    r = lims_client.post("/api/users/", json=INVITE, headers=auth_header(admin_token))
    assert r.status_code == 201
    body = r.json()
    assert body["email"] == INVITE["email"]
    assert body["role"] == "engineer"
    assert body["is_active"] is True

    user = db_session.query(User).filter(User.email == INVITE["email"]).one()
    assert user.password_hash is None  # no password until the link is used

    token = db_session.query(PasswordResetToken).filter(PasswordResetToken.user_id == user.id).one()
    assert token.purpose == "invite"
    assert token.used_at is None


def test_invited_user_cannot_login_before_setting_password(lims_client, admin_token, auth_header):
    lims_client.post("/api/users/", json=INVITE, headers=auth_header(admin_token))
    r = lims_client.post(
        "/api/auth/login", data={"username": INVITE["email"], "password": "anything-at-all-1"}
    )
    assert r.status_code == 401


def test_invite_completion_full_round_trip(
    lims_client, db_session, admin_user, admin_token, auth_header
):
    """Invite → set password through the shared reset endpoint → login."""
    lims_client.post("/api/users/", json=INVITE, headers=auth_header(admin_token))
    user = db_session.query(User).filter(User.email == INVITE["email"]).one()

    # Mint the raw link token the same way the endpoint does (raw tokens
    # are never stored; see the password-reset suite for the rationale).
    from services.lims.app.api.auth import issue_password_token

    raw = issue_password_token(db_session, user, purpose="invite")
    db_session.commit()

    r = lims_client.post(
        "/api/auth/reset-password",
        json={"token": raw, "new_password": "welcome-aboard-pw-1"},
    )
    assert r.status_code == 204

    r = lims_client.post(
        "/api/auth/login",
        data={"username": INVITE["email"], "password": "welcome-aboard-pw-1"},
    )
    assert r.status_code == 200


def test_invite_requires_admin(lims_client, engineer_token, auth_header):
    r = lims_client.post("/api/users/", json=INVITE, headers=auth_header(engineer_token))
    assert r.status_code == 403


def test_invite_duplicate_email_409(lims_client, admin_token, auth_header, engineer_user):
    dup = {**INVITE, "email": engineer_user.email}
    r = lims_client.post("/api/users/", json=dup, headers=auth_header(admin_token))
    assert r.status_code == 409


def test_update_role_and_deactivate(lims_client, admin_token, auth_header, engineer_user):
    r = lims_client.patch(
        f"/api/users/{engineer_user.id}",
        json={"role": "pi", "is_active": False},
        headers=auth_header(admin_token),
    )
    assert r.status_code == 200
    assert r.json()["role"] == "pi"
    assert r.json()["is_active"] is False

    # Deactivated users cannot log in.
    r = lims_client.post(
        "/api/auth/login", data={"username": engineer_user.email, "password": "eng123"}
    )
    assert r.status_code == 401


def test_update_requires_admin(lims_client, engineer_token, auth_header, viewer_user):
    r = lims_client.patch(
        f"/api/users/{viewer_user.id}",
        json={"role": "engineer"},
        headers=auth_header(engineer_token),
    )
    assert r.status_code == 403


def test_admin_cannot_demote_self(lims_client, admin_user, admin_token, auth_header):
    r = lims_client.patch(
        f"/api/users/{admin_user.id}",
        json={"role": "viewer"},
        headers=auth_header(admin_token),
    )
    assert r.status_code == 400


def test_admin_cannot_deactivate_self(lims_client, admin_user, admin_token, auth_header):
    r = lims_client.patch(
        f"/api/users/{admin_user.id}",
        json={"is_active": False},
        headers=auth_header(admin_token),
    )
    assert r.status_code == 400


def test_update_cross_org_user_404(lims_client, admin_token, auth_header, org2_engineer):
    """Org isolation: an admin cannot even see another org's user."""
    r = lims_client.patch(
        f"/api/users/{org2_engineer.id}",
        json={"is_active": False},
        headers=auth_header(admin_token),
    )
    assert r.status_code == 404
