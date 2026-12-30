"""Tests for the SQLAlchemy audit-log event listener.

Coverage:
- Create / update / delete on an audited table produces AuditLog rows.
- The audit row carries the right action / resource_type / resource_id.
- Updates capture before/after column diffs.
- Tables in EXCLUDED_TABLES are NOT audited.
- The audit_logs table itself is never audited (no recursion).
- User/org context from a contextvar flows into the audit row.
- Mutations outside any context produce anonymous audit rows.
- Rollback wipes both the source mutation AND the audit entry
  (atomic audit guarantee).
"""

from __future__ import annotations

import uuid
from typing import Generator

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from services.shared.audit import (
    AuditContext,
    EXCLUDED_TABLES,
    audit_context,
    install_audit_listeners,
)
from services.shared.db.base import Base
from services.shared.db.models import (
    AuditLog,
    Calibration,
    CalibrationStatus,
    Instrument,
    InstrumentStatus,
    Organization,
    User,
    UserRole,
)

# ---------------------------------------------------------------------------
# Local fixtures — independent of services/shared/tests/conftest.py so the
# audit listener is wired exactly once per test on a clean Session class.
# ---------------------------------------------------------------------------


@pytest.fixture()
def db_engine():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
        echo=False,
    )
    Base.metadata.create_all(bind=engine)
    yield engine
    Base.metadata.drop_all(bind=engine)


@pytest.fixture()
def SessionClass(db_engine):
    # `expire_on_commit=False` matches the production factory in
    # services/shared/db/base.py. Without it, the test session
    # expires attribute state on every commit, which makes
    # `attr.load_history()` lose the "before" side of UPDATE diffs.
    sm = sessionmaker(autocommit=False, autoflush=False, bind=db_engine, expire_on_commit=False)
    install_audit_listeners(sm)
    return sm


@pytest.fixture()
def session(SessionClass) -> Generator[Session, None, None]:
    s = SessionClass()
    try:
        yield s
    finally:
        s.close()


@pytest.fixture()
def org(session: Session) -> Organization:
    o = Organization(name="Acme Reliability", slug="acme-rel")
    session.add(o)
    session.commit()
    session.refresh(o)
    return o


@pytest.fixture()
def user(session: Session, org: Organization) -> User:
    u = User(
        organization_id=org.id,
        email="ops@acme.example",
        name="Ops Engineer",
        role=UserRole.ENGINEER,
        password_hash="x",
        is_active=True,
    )
    session.add(u)
    session.commit()
    session.refresh(u)
    return u


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def _audit_rows(session: Session, resource_type: str) -> list[AuditLog]:
    return (
        session.query(AuditLog)
        .filter(AuditLog.resource_type == resource_type)
        .order_by(AuditLog.timestamp.asc())
        .all()
    )


def test_create_writes_audit_row(session: Session, org: Organization):
    """INSERT on an audited table produces a `create:<table>` audit row."""
    inst = Instrument(
        organization_id=org.id,
        name="SEM-A",
        vendor="Zeiss",
        model="Sigma",
        serial="S1",
        interface="visa_usb",
        location="Imaging",
        status=InstrumentStatus.ONLINE,
    )
    session.add(inst)
    session.commit()

    rows = _audit_rows(session, "instruments")
    assert len(rows) == 1
    assert rows[0].action == "create:instruments"
    assert rows[0].resource_id == inst.id
    assert rows[0].details and "snapshot" in rows[0].details


def test_update_writes_before_after_diff(session: Session, org: Organization):
    """UPDATE on an audited table captures column-level before/after diffs."""
    inst = Instrument(
        organization_id=org.id,
        name="SEM-A",
        vendor="Zeiss",
        model="Sigma",
        serial="S1",
        interface="visa_usb",
        location="Imaging",
        status=InstrumentStatus.ONLINE,
    )
    session.add(inst)
    session.commit()

    # Mutate one column.
    inst.status = InstrumentStatus.MAINTENANCE
    session.commit()

    rows = _audit_rows(session, "instruments")
    assert len(rows) == 2  # create + update
    update_row = rows[1]
    assert update_row.action == "update:instruments"
    diff = update_row.details["diff"]
    assert "status" in diff
    # The serializer coerces non-scalar values via `str()`. For an
    # `Enum(str)` member that gives the .value, not "EnumClass.MEMBER",
    # which is what we want — the value is the canonical wire form.
    assert diff["status"]["before"] == InstrumentStatus.ONLINE.value
    assert diff["status"]["after"] == InstrumentStatus.MAINTENANCE.value


def test_delete_writes_audit_row(session: Session, org: Organization):
    inst = Instrument(
        organization_id=org.id,
        name="SEM-A",
        vendor="Zeiss",
        model="Sigma",
        serial="S1",
        interface="visa_usb",
        location="Imaging",
        status=InstrumentStatus.ONLINE,
    )
    session.add(inst)
    session.commit()
    inst_id = inst.id

    session.delete(inst)
    session.commit()

    rows = _audit_rows(session, "instruments")
    actions = [r.action for r in rows]
    assert "delete:instruments" in actions
    delete_row = next(r for r in rows if r.action == "delete:instruments")
    assert delete_row.resource_id == inst_id


def test_audit_logs_table_never_audited(session: Session, org: Organization):
    """The audit_logs table is in EXCLUDED_TABLES — writes to it must
    not produce recursive audit rows."""
    inst = Instrument(
        organization_id=org.id,
        name="SEM-A",
        vendor="Zeiss",
        model="Sigma",
        serial="S1",
        interface="visa_usb",
        location="Imaging",
        status=InstrumentStatus.ONLINE,
    )
    session.add(inst)
    session.commit()

    # Exactly one audit row for the Instrument insert. No rows where
    # resource_type='audit_logs'.
    assert _audit_rows(session, "audit_logs") == []
    assert "audit_logs" in EXCLUDED_TABLES


def test_user_context_flows_into_audit_row(session: Session, org: Organization, user: User):
    """Mutations made under an AuditContext carry the user/org IDs."""
    with audit_context(
        AuditContext(user_id=user.id, organization_id=org.id, method="POST", path="/x")
    ):
        inst = Instrument(
            organization_id=org.id,
            name="SEM-B",
            vendor="Zeiss",
            model="Sigma",
            serial="S2",
            interface="visa_usb",
            location="Imaging",
            status=InstrumentStatus.ONLINE,
        )
        session.add(inst)
        session.commit()

    rows = _audit_rows(session, "instruments")
    assert len(rows) == 1
    row = rows[0]
    assert row.user_id == user.id
    assert row.organization_id == org.id
    assert row.method == "POST"
    assert row.path == "/x"


def test_session_info_context_flows_into_audit_row(session: Session, org: Organization, user: User):
    """The listener reads the actor from session.info — NOT only the contextvar.

    This is the path that matters under FastAPI: sync dependencies and sync
    endpoints run in SEPARATE threadpool calls with independent contextvar
    contexts, so a contextvar set in get_current_user never reaches the
    endpoint's commit. get_current_user therefore also stashes the context on
    db.info, which the session shares across the whole request. Here we set
    ONLY session.info (the contextvar stays empty) and the audit row must
    still be attributed — without this, every authenticated write 500s on the
    NOT NULL audit_logs.organization_id.
    """
    session.info["audit_context"] = AuditContext(
        user_id=user.id,
        organization_id=org.id,
        method="POST",
        path="/api/v1/vm/feature-sets",
    )
    inst = Instrument(
        organization_id=org.id,
        name="SEM-C",
        vendor="Zeiss",
        model="Sigma",
        serial="S3",
        interface="visa_usb",
        location="Imaging",
        status=InstrumentStatus.ONLINE,
    )
    session.add(inst)
    session.commit()

    rows = _audit_rows(session, "instruments")
    assert len(rows) == 1
    assert rows[0].user_id == user.id
    assert rows[0].organization_id == org.id
    assert rows[0].path == "/api/v1/vm/feature-sets"


def test_mutations_without_context_are_anonymous(session: Session, org: Organization):
    """No context set → NULL user_id / organization_id on the audit row."""
    inst = Instrument(
        organization_id=org.id,
        name="SEM-C",
        vendor="Zeiss",
        model="Sigma",
        serial="S3",
        interface="visa_usb",
        location="Imaging",
        status=InstrumentStatus.ONLINE,
    )
    session.add(inst)
    session.commit()

    rows = _audit_rows(session, "instruments")
    assert rows[0].user_id is None
    # The listener attributes the audit row to the MUTATED ROW's org even
    # without request context (audit_logs.organization_id is guaranteed);
    # only the acting user is anonymous. (Spec updated in Phase 4.1 — the
    # original expected NULL org, which predates the listener hardening.)
    assert rows[0].organization_id == org.id


def test_excluded_table_not_audited(session: Session, org: Organization):
    """Tables in EXCLUDED_TABLES produce no audit rows.

    `audit_logs` is in EXCLUDED_TABLES. We manually insert an
    AuditLog row and assert the count increases by exactly 1 — i.e.
    the listener didn't recursively produce another audit row for
    the audit_logs insert itself.
    """
    before = session.query(AuditLog).count()
    al = AuditLog(action="manual", resource_type="something")
    session.add(al)
    session.commit()
    after = session.query(AuditLog).count()

    assert after - before == 1  # exactly our manual row; no recursion


def test_rollback_wipes_audit_row(session: Session, org: Organization):
    """A rolled-back transaction must not leave the audit row behind."""
    inst = Instrument(
        organization_id=org.id,
        name="SEM-D",
        vendor="Zeiss",
        model="Sigma",
        serial="S4",
        interface="visa_usb",
        location="Imaging",
        status=InstrumentStatus.ONLINE,
    )
    session.add(inst)
    session.flush()  # surfaces audit row to before_commit pipeline
    session.rollback()

    assert _audit_rows(session, "instruments") == []


def test_no_audit_row_for_unmodified_dirty_object(session: Session, org: Organization):
    """`session.dirty` can include objects with no actual column change.
    The listener uses `is_modified` to filter those out."""
    inst = Instrument(
        organization_id=org.id,
        name="SEM-E",
        vendor="Zeiss",
        model="Sigma",
        serial="S5",
        interface="visa_usb",
        location="Imaging",
        status=InstrumentStatus.ONLINE,
    )
    session.add(inst)
    session.commit()

    # Re-attach by access; no attribute mutation.
    _ = inst.name
    session.commit()

    rows = _audit_rows(session, "instruments")
    assert len(rows) == 1  # create only, no spurious update
    assert rows[0].action == "create:instruments"


def test_multiple_objects_in_one_commit(session: Session, org: Organization):
    """A single commit that mutates multiple objects produces one audit
    row per object, all atomically with the source transaction."""
    from datetime import datetime, timedelta, timezone

    inst = Instrument(
        organization_id=org.id,
        name="SEM-F",
        vendor="Zeiss",
        model="Sigma",
        serial="S6",
        interface="visa_usb",
        location="Imaging",
        status=InstrumentStatus.ONLINE,
    )
    session.add(inst)
    session.flush()
    now = datetime.now(timezone.utc)
    cal = Calibration(
        organization_id=org.id,
        instrument_id=inst.id,
        certificate_id="CAL-Z",
        issued_at=now,
        expires_at=now + timedelta(days=365),
        status=CalibrationStatus.VALID,
        provider="metrology lab",
    )
    session.add(cal)
    session.commit()

    inst_creates = [
        r for r in _audit_rows(session, "instruments") if r.action == "create:instruments"
    ]
    cal_creates = [
        r for r in _audit_rows(session, "calibrations") if r.action == "create:calibrations"
    ]
    assert len(inst_creates) == 1
    assert len(cal_creates) == 1


def test_credentials_and_relationships_do_not_enter_audit_rows(session, user):
    from sqlalchemy import inspect
    from services.shared.audit.listener import _audit_value

    created = _audit_rows(session, "users")[0].details["snapshot"]
    assert created["password_hash"] == "[redacted]"
    assert created.keys() == {column.key for column in inspect(user).mapper.column_attrs}
    user.password_hash = "changed-test-value"
    session.commit()
    updated = _audit_rows(session, "users")[-1].details["diff"]
    assert updated["password_hash"] == {"before": "[redacted]", "after": "[redacted]"}
    assert "changed-test-value" not in str(updated)
    nested = {"rows": [{"client_secret": "private-test-value", "unit": "nm"}]}
    rendered = _audit_value("settings", nested)
    assert "private-test-value" not in rendered and "nm" in rendered
    assert nested["rows"][0]["client_secret"] == "private-test-value"
    assert _audit_value("token_hash", "opaque") == "[redacted]"


def test_tenant_session_keeps_actor_for_dedicated_writes(SessionClass, user, monkeypatch):
    from services.shared.db import deps
    from services.shared.tenancy.session import SESSION_TENANT_KEY

    monkeypatch.setattr(deps, "SessionLocal", SessionClass)
    sessions = deps.get_tenant_db(user)
    db = next(sessions)
    try:
        assert db.info[SESSION_TENANT_KEY] == str(user.organization_id)
        assert db.info["audit_context"].user_id == user.id
        account = db.get(User, user.id)
        account.name = "Audited update"
        db.commit()
        assert db.info[SESSION_TENANT_KEY] == str(user.organization_id)
        event = _audit_rows(db, "users")[-1]
        assert event.user_id == user.id and event.organization_id == user.organization_id
        assert event.details["diff"]["name"]["after"] == "Audited update"
    finally:
        sessions.close()
