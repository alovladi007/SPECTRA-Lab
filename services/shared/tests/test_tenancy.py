"""Tests for the Postgres-RLS tenant-isolation module.

Two layers:

  1. Unit tests on the `tenancy` module's plumbing (SQLite-safe). These
     verify the no-op-on-non-Postgres behavior and the GUC-name
     constants — they don't exercise actual RLS.

  2. Postgres-only integration tests (`@pytest.mark.postgres`) that
     create two orgs in `admin` mode, then switch context and verify
     the database itself refuses to return another org's rows. Skipped
     when `DATABASE_URL` doesn't point at a Postgres instance — those
     tests run in CI's Integration Tests job which has a Postgres
     service container.

  3. A pure-Python audit test that the migration's `TENANT_TABLES`
     list matches every model with an `organization_id` column —
     guarding against forgotten-to-add-this regressions when new
     tenant-scoped tables land.
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from typing import Generator
from uuid import uuid4

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from services.shared.db.base import Base
from services.shared.db.models import Instrument, InstrumentStatus, Organization, User, UserRole
from services.shared.tenancy import (
    ADMIN_TENANT_VALUE,
    TENANT_GUC,
    clear_session_tenant,
    set_session_tenant,
    with_admin_tenancy,
)

# ---------------------------------------------------------------------------
# Layer 1 — plumbing tests, SQLite-safe
# ---------------------------------------------------------------------------


@pytest.fixture()
def sqlite_session() -> Generator[Session, None, None]:
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    sm = sessionmaker(autocommit=False, autoflush=False, bind=engine, expire_on_commit=False)
    s = sm()
    try:
        yield s
    finally:
        s.close()
        Base.metadata.drop_all(bind=engine)


def test_set_session_tenant_is_noop_on_sqlite(sqlite_session: Session):
    """SQLite has no GUC — the helper must short-circuit silently."""
    # Should not raise.
    set_session_tenant(sqlite_session, str(uuid4()))
    set_session_tenant(sqlite_session, ADMIN_TENANT_VALUE)
    clear_session_tenant(sqlite_session)


def test_admin_context_manager_is_noop_on_sqlite(sqlite_session: Session):
    """The admin context manager must yield the same session unchanged."""
    with with_admin_tenancy(sqlite_session) as s:
        assert s is sqlite_session


def test_set_session_tenant_rejects_non_uuid_non_admin(sqlite_session: Session):
    """Anything that isn't a UUID or the admin literal must fail loudly."""
    with pytest.raises(ValueError):
        # Even though SQLite ignores the SET LOCAL, the UUID validation
        # runs first and rejects garbage before we try to interpolate.
        set_session_tenant(sqlite_session, "not-a-uuid-and-not-admin")


def test_guc_constant_is_namespaced():
    """The GUC name must use the `spectra.` prefix so it survives a
    Postgres restart (un-prefixed custom GUCs are session-only)."""
    assert TENANT_GUC.startswith("spectra.")


def test_tenant_tables_list_matches_metadata():
    """Every organization_id-bearing table in the canonical schema must be
    covered by SOME RLS migration (0009/0010/0016/0017/0019/0020).

    Catches the regression where a new tenant-scoped table is added to
    models but never RLS'd — it would silently bypass tenant isolation.
    (Originally this compared only migration 0009's list; Phase 2 extended
    RLS across five more migrations, so the audit now unions them all.)
    """
    import importlib.util
    import re as _re

    versions_dir = os.path.join(os.path.dirname(__file__), "..", "..", "..", "alembic", "versions")

    def _load(fname):
        path = os.path.join(versions_dir, fname)
        spec = importlib.util.spec_from_file_location("_mig_" + fname[:8], path)
        mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
        spec.loader.exec_module(mod)  # type: ignore[union-attr]
        return mod

    covered: set[str] = set()
    covered |= set(_load("20260512_1100_0009_tenant_isolation_rls.py").TENANT_TABLES)
    covered |= {
        t for t, _, _ in _load("20260512_1400_0010_backfill_org_id_and_rls.py").BACKFILL_PLAN
    }
    covered |= {"pc_jobs"}  # 0016 (single table, list inlined in upgrade())
    covered |= set(_load("20260712_2200_0017_simulation_island_tables.py").TABLES)
    covered |= set(_load("20260715_1800_0020_cvd_family_org_rename_rls.py").TABLES)
    # 0019 keeps its list inside upgrade() — parse it.
    with open(os.path.join(versions_dir, "20260715_1400_0019_pvd_cmp_tenant_isolation.py")) as fh:
        src_0019 = fh.read()
    covered |= set(_re.findall(r'"((?:pvd|cmp)_\w+)"', src_0019))
    covered |= {_load("20260716_1200_0021_notifications.py").TABLE}  # Phase 6.2
    covered |= {_load("20260803_1000_0024_password_reset_tokens.py").TABLE}  # Phase 7
    covered |= {_load("20260804_1200_0025_user_sessions.py").TABLE}  # Phase 7c

    tenant_in_migration = covered

    # Tables in the SQLAlchemy metadata that have an organization_id.
    tenant_in_models = {
        t.name
        for t in Base.metadata.tables.values()
        if "organization_id" in {c.name for c in t.columns}
    }

    missing = tenant_in_models - tenant_in_migration
    extra = tenant_in_migration - tenant_in_models
    assert not missing, (
        f"Tables with organization_id not covered by ANY RLS migration: {sorted(missing)}. "
        f"Write a follow-up migration applying the tenant_isolation policy."
    )
    # `extra` (migration lists mention tables absent from metadata) is not
    # asserted: this test may run with partial model imports; the missing-
    # direction is the security-relevant one.


# ---------------------------------------------------------------------------
# Layer 2 — Postgres integration tests
# ---------------------------------------------------------------------------

# A skip marker for tests that need a real Postgres. The Integration
# Tests CI job sets DATABASE_URL to point at a Postgres service container;
# the unit-test job runs against SQLite and skips these.
_DB_URL = os.getenv("DATABASE_URL", "")
postgres_only = pytest.mark.skipif(
    not _DB_URL.startswith("postgresql"),
    reason="Postgres-only test; set DATABASE_URL to a postgresql:// URL to run",
)


@pytest.fixture(scope="module")
def _ensure_non_superuser_role():
    """Idempotently create a non-superuser role for the RLS tests.

    Postgres superusers and roles with BYPASSRLS *always* skip RLS,
    even with FORCE ROW LEVEL SECURITY on the table. The container
    role used by the CI Postgres service (`spectra`) is a superuser
    by default, so these tests connect as a separate non-superuser
    role (`spectra_rls_test`) created on demand.

    In production this is handled by deployment config: the app
    database user must NOT be superuser and must NOT have BYPASSRLS.
    That's a documented deployment requirement, separate from this
    test.
    """
    if not _DB_URL.startswith("postgresql"):
        return
    admin_engine = create_engine(_DB_URL, isolation_level="AUTOCOMMIT")
    with admin_engine.connect() as conn:
        # Create the role idempotently. NOBYPASSRLS is the default but
        # spelled out for clarity.
        conn.execute(
            text(
                """
                DO $$ BEGIN
                    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'spectra_rls_test') THEN
                        CREATE ROLE spectra_rls_test
                            LOGIN PASSWORD 'rls_test_pwd'
                            NOSUPERUSER NOBYPASSRLS NOCREATEDB NOCREATEROLE NOINHERIT;
                    END IF;
                END $$;
                """
            )
        )
        # Grant SELECT/INSERT/UPDATE/DELETE on every public table — same
        # privilege envelope an app role would have in production.
        conn.execute(
            text(
                """
                GRANT USAGE ON SCHEMA public TO spectra_rls_test;
                GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public
                    TO spectra_rls_test;
                """
            )
        )
    admin_engine.dispose()


def _rls_role_url() -> str:
    """Return the DATABASE_URL rewritten to connect as the non-superuser role."""
    # Crude but sufficient for the standard postgresql+psycopg URL form.
    return (
        _DB_URL.replace(
            "postgresql+psycopg://spectra:",
            "postgresql+psycopg://spectra_rls_test:rls_test_pwd@",
            1,
        ).replace(
            "test@",
            "@",
            1,  # strip the original password segment we left behind
        )
        if "@" in _DB_URL
        else _DB_URL
    )


@pytest.fixture()
def pg_session(_ensure_non_superuser_role) -> Generator[Session, None, None]:
    """A session bound to the Postgres URL via the non-superuser RLS role.

    Schema migration is performed by CI (the integration job runs
    `alembic upgrade head` as the superuser role before invoking
    pytest); this fixture only opens read/write sessions.
    """
    if not _DB_URL.startswith("postgresql"):
        pytest.skip("Postgres-only test")
    # Re-use the DATABASE_URL but swap the user portion for our
    # non-superuser role. We use the bare URL form (no `+psycopg`)
    # plus an explicit driver to keep this robust to DB_URL variations.
    from urllib.parse import urlparse, urlunparse

    parsed = urlparse(_DB_URL)
    netloc = f"spectra_rls_test:rls_test_pwd@{parsed.hostname}"
    if parsed.port:
        netloc += f":{parsed.port}"
    rls_url = urlunparse(parsed._replace(netloc=netloc))

    engine = create_engine(rls_url)
    sm = sessionmaker(autocommit=False, autoflush=False, bind=engine, expire_on_commit=False)
    s = sm()
    try:
        yield s
    finally:
        s.rollback()
        s.close()
        engine.dispose()


# NOTE on the Postgres integration tests below
# ---------------------------------------------
# Several SQLAlchemy models (`Instrument`, `APIKey`, `Calibration`, ...)
# have drifted from the live alembic-created schema — the columns
# declared on the model don't all exist in the database. That's the
# orphan-tables / schema-drift gap tracked separately as Phase A.next.
#
# To keep these RLS tests independent of that drift, they operate on
# `audit_logs` via raw SQL using only the columns we know exist (created
# by migration 0005 + 0006). The point is to prove RLS works end-to-end
# under Postgres, not to verify any particular ORM model's mapping.


@postgres_only
def test_rls_filters_cross_tenant_reads(pg_session: Session):
    """Org A's session must not be able to read Org B's audit_logs."""
    org_a_id = uuid4()
    org_b_id = uuid4()

    # Bootstrap two orgs + audit rows under admin mode.
    with with_admin_tenancy(pg_session):
        for org_id in (org_a_id, org_b_id):
            pg_session.execute(
                text("INSERT INTO organizations (id, name, slug) " "VALUES (:id, :name, :slug)"),
                {"id": org_id, "name": f"Org-{org_id}", "slug": str(org_id)[:8]},
            )
            pg_session.execute(
                text(
                    "INSERT INTO audit_logs (id, organization_id, action, resource_type) "
                    "VALUES (:id, :org, :a, :rt)"
                ),
                {"id": uuid4(), "org": org_id, "a": "test", "rt": f"probe-{org_id}"},
            )
        pg_session.commit()

    # Switch to org A's context. RLS should hide org B's audit row.
    set_session_tenant(pg_session, str(org_a_id))
    visible = (
        pg_session.execute(text("SELECT organization_id FROM audit_logs WHERE action = 'test'"))
        .scalars()
        .all()
    )
    assert org_a_id in visible
    assert org_b_id not in visible
    pg_session.rollback()

    # Org B's context — opposite.
    set_session_tenant(pg_session, str(org_b_id))
    visible = (
        pg_session.execute(text("SELECT organization_id FROM audit_logs WHERE action = 'test'"))
        .scalars()
        .all()
    )
    assert org_b_id in visible
    assert org_a_id not in visible
    pg_session.rollback()


@postgres_only
def test_rls_empty_guc_returns_zero_rows(pg_session: Session):
    """With no tenant context, RLS must fail-closed (return nothing)."""
    org_id = uuid4()
    with with_admin_tenancy(pg_session):
        pg_session.execute(
            text("INSERT INTO organizations (id, name, slug) VALUES (:id, :n, :s)"),
            {"id": org_id, "n": f"Org-{org_id}", "s": str(org_id)[:8]},
        )
        pg_session.execute(
            text(
                "INSERT INTO audit_logs (id, organization_id, action, resource_type) "
                "VALUES (:id, :org, 'empty-test', 'probe')"
            ),
            {"id": uuid4(), "org": org_id},
        )
        pg_session.commit()

    clear_session_tenant(pg_session)
    # Confirm the GUC really is empty.
    val = pg_session.execute(text(f"SELECT current_setting('{TENANT_GUC}', true)")).scalar()
    assert val in ("", None)
    # Query returns zero rows even though we know one exists.
    count = pg_session.execute(
        text("SELECT count(*) FROM audit_logs WHERE action = 'empty-test'")
    ).scalar()
    assert count == 0
    pg_session.rollback()


@postgres_only
def test_rls_with_check_blocks_cross_tenant_inserts(pg_session: Session):
    """Inserting a row with a different org_id than the GUC says must
    be rejected by Postgres before commit."""
    from sqlalchemy.exc import IntegrityError, ProgrammingError

    org_a_id = uuid4()
    org_b_id = uuid4()

    with with_admin_tenancy(pg_session):
        for org_id in (org_a_id, org_b_id):
            pg_session.execute(
                text("INSERT INTO organizations (id, name, slug) VALUES (:id, :n, :s)"),
                {"id": org_id, "n": f"Org-{org_id}", "s": str(org_id)[:8]},
            )
        pg_session.commit()

    set_session_tenant(pg_session, str(org_a_id))
    # Attempt to write an audit row for org B from an org-A-scoped session.
    with pytest.raises((IntegrityError, ProgrammingError)):
        pg_session.execute(
            text(
                "INSERT INTO audit_logs (organization_id, action, resource_type) "
                "VALUES (:org, 'cross', 'probe')"
            ),
            {"org": org_b_id},
        )
        pg_session.flush()
    pg_session.rollback()
