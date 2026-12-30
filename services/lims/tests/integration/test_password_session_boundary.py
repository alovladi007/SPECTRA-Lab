"""Password recovery must retire older refresh credentials for this account only."""

from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from services.lims.app.api import account, auth
from services.shared.auth import jwt, revocation
from services.shared.db.models import PasswordResetToken, UserSession

pytestmark = pytest.mark.integration
NEW_PASSWORD = "local-fixture-replacement-42"


@pytest.fixture(autouse=True)
def isolated_revocations(monkeypatch):
    monkeypatch.delenv("REDIS_URL", raising=False)
    monkeypatch.delenv("SMTP_HOST", raising=False)
    revocation.reset_store_for_tests()
    yield
    revocation.reset_store_for_tests()


def login(client, user, password="eng123"):
    response = client.post("/api/auth/login", data={"username": user.email, "password": password})
    assert response.status_code == 200
    return response.json()


def refresh(client, pair):
    return client.post("/api/auth/refresh", json={"refresh_token": pair["refresh_token"]})


def reset(client, token):
    return client.post(
        "/api/auth/reset-password", json={"token": token, "new_password": NEW_PASSWORD}
    )


def test_email_confirmation_link_only_confirms_an_email(lims_client, db_session, engineer_user):
    pair = login(lims_client, engineer_user)
    engineer_user.extra_metadata = {"pending_email": "replacement@example.invalid"}
    raw = auth.issue_password_token(db_session, engineer_user, purpose="email_change")
    db_session.commit()

    denied = reset(lims_client, raw)
    assert denied.status_code == 400
    assert denied.json() == reset(lims_client, "unknown").json()
    assert db_session.query(PasswordResetToken).one().used_at is None
    assert refresh(lims_client, pair).status_code == 200
    assert lims_client.post("/api/auth/confirm-email", json={"token": raw}).status_code == 204
    db_session.expire_all()
    assert engineer_user.email == "replacement@example.invalid"
    login(lims_client, engineer_user)


@pytest.mark.parametrize(
    "invalid", ["purpose", "organization", "inactive", "existing_password_invite", "sso_reset"]
)
def test_invalid_recovery_link_leaves_account_untouched(
    lims_client, db_session, engineer_user, org2, invalid
):
    if invalid == "sso_reset":
        engineer_user.password_hash = None
    before = engineer_user.password_hash
    raw = auth.issue_password_token(db_session, engineer_user)
    db_session.flush()
    row = db_session.query(PasswordResetToken).one()
    if invalid == "purpose":
        row.purpose = "other"
    elif invalid == "organization":
        row.organization_id = org2.id
    elif invalid == "inactive":
        engineer_user.is_active = False
    elif invalid == "existing_password_invite":
        # Invitations can initialize a passwordless account only.
        row.purpose = "invite"
    db_session.commit()
    assert reset(lims_client, raw).status_code == 400
    db_session.expire_all()
    assert engineer_user.password_hash == before
    assert row.used_at is None


@pytest.mark.parametrize(
    "flow,other_fixture,other_pw",
    [("reset", "viewer_user", "view123"), ("change", "org2_engineer", "beta123")],
)
def test_password_replacement_retires_recorded_and_unrecorded_refresh_tokens(
    lims_client,
    db_session,
    engineer_user,
    engineer_token,
    auth_header,
    request,
    flow,
    other_fixture,
    other_pw,
):
    # The fixture pair predates the change and has no session row. Other
    # issuers, including SSO, can legitimately mint such pairs.
    first = login(lims_client, engineer_user)
    second = refresh(lims_client, login(lims_client, engineer_user)).json()
    other_user = request.getfixturevalue(other_fixture)
    other = login(lims_client, other_user, other_pw)
    assert db_session.query(UserSession).count() == 3
    old_ids = [jwt.decode_token(p["refresh_token"])["jti"] for p in (first, second)]
    engineer_user.extra_metadata = {"retained": "test"}
    db_session.commit()

    if flow == "reset":
        raw = auth.issue_password_token(db_session, engineer_user)
        db_session.commit()
        response = reset(lims_client, raw)
    else:
        response = lims_client.post(
            "/api/auth/change-password",
            json={"current_password": "eng123", "new_password": NEW_PASSWORD},
            headers=auth_header(first),
        )
    assert response.status_code == 204
    db_session.expire_all()
    assert engineer_user.extra_metadata["retained"] == "test"
    assert db_session.query(UserSession).one().user_id == other_user.id
    assert all(revocation.is_jti_revoked(jti) for jti in old_ids)

    # Simulate a fresh process without a shared revocation cache.
    revocation.reset_store_for_tests()
    for pair in (first, second, engineer_token):
        assert refresh(lims_client, pair).status_code == 401
    assert refresh(lims_client, other).status_code == 200
    fresh = login(lims_client, engineer_user, NEW_PASSWORD)
    assert refresh(lims_client, fresh).status_code == 200


def test_immediate_login_in_same_jwt_second(lims_client, db_session, engineer_user, monkeypatch):
    instant = datetime.now(timezone.utc)

    class FrozenClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return instant.astimezone(tz) if tz else instant.replace(tzinfo=None)

    monkeypatch.setattr(jwt, "datetime", FrozenClock)
    monkeypatch.setattr(auth, "datetime", FrozenClock)
    old = login(lims_client, engineer_user)
    raw = auth.issue_password_token(db_session, engineer_user)
    db_session.commit()
    assert reset(lims_client, raw).status_code == 204
    fresh = login(lims_client, engineer_user, NEW_PASSWORD)
    revocation.reset_store_for_tests()
    old_claims = jwt.decode_token(old["refresh_token"])
    assert old_claims["iat"] == jwt.decode_token(fresh["refresh_token"])["iat"]
    assert refresh(lims_client, old).status_code == 401
    rotated = refresh(lims_client, fresh)
    assert rotated.status_code == 200
    assert refresh(lims_client, rotated.json()).status_code == 200

    # The SSO callback issues an ordinary pair without first writing to
    # the LIMS ledger. A clearly later pair must still work.
    instant += timedelta(seconds=2)
    later = jwt.create_token_pair(
        user_id=str(engineer_user.id),
        org_id=str(engineer_user.organization_id),
        role=engineer_user.role.value,
        email=engineer_user.email,
    )
    assert refresh(lims_client, later).status_code == 200


def test_confirmed_email_does_not_restore_older_sessions(
    lims_client, db_session, engineer_user, auth_header, monkeypatch
):
    old = login(lims_client, engineer_user)
    raw = auth.issue_password_token(db_session, engineer_user)
    db_session.commit()
    assert reset(lims_client, raw).status_code == 204
    fresh = login(lims_client, engineer_user, NEW_PASSWORD)
    notices = []
    monkeypatch.setattr(account, "send_email", lambda **msg: notices.append(msg))
    response = lims_client.post(
        "/api/auth/change-email",
        headers=auth_header(fresh),
        json={"new_email": "confirmed@example.invalid", "current_password": NEW_PASSWORD},
    )
    assert response.status_code == 204
    notice = next(msg for msg in notices if msg["to"] == "confirmed@example.invalid")
    token = notice["body_text"].split("?token=")[1].split()[0]
    assert lims_client.post("/api/auth/confirm-email", json={"token": token}).status_code == 204
    db_session.expire_all()
    assert engineer_user.email == "confirmed@example.invalid"
    revocation.reset_store_for_tests()
    assert refresh(lims_client, old).status_code == 401
    assert refresh(lims_client, fresh).status_code == 200


def test_failed_change_does_not_revoke_sessions(
    lims_client, db_session, engineer_user, auth_header
):
    pair = login(lims_client, engineer_user)
    response = lims_client.post(
        "/api/auth/change-password",
        json={"current_password": "incorrect", "new_password": NEW_PASSWORD},
        headers=auth_header(pair),
    )
    assert response.status_code == 403
    assert db_session.query(UserSession).one().user_id == engineer_user.id
    assert refresh(lims_client, pair).status_code == 200


def test_failed_reset_commit_preserves_session_and_link(
    lims_client, db_session, engineer_user, monkeypatch
):
    pair = login(lims_client, engineer_user)
    raw = auth.issue_password_token(db_session, engineer_user)
    db_session.commit()

    def fail_commit():
        raise RuntimeError("simulated commit failure")

    with monkeypatch.context() as scoped:
        scoped.setattr(db_session, "commit", fail_commit)
        with TestClient(lims_client.app, raise_server_exceptions=False) as client:
            assert reset(client, raw).status_code == 500
    db_session.rollback()
    assert db_session.query(PasswordResetToken).one().used_at is None
    assert db_session.query(UserSession).one().user_id == engineer_user.id
    assert refresh(lims_client, pair).status_code == 200
    assert reset(lims_client, raw).status_code == 204
