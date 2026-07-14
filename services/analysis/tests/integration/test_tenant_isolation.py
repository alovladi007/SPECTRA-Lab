"""Integration tests: pvd/cmp tenant isolation is enforced BY THE DATABASE.

Phase 2.2a accept criterion — an org-A session cannot read or write org-B
rows on the pvd_*/cmp_* families. These tables carry FORCEd RLS
(tenant_isolation, migration 0019) and requests run under get_tenant_db,
which SET LOCALs the caller's org GUC; the policy does the rest.

PG-only: SQLite has no RLS (the unit suite covers everything else). The CI
integration job runs against the postgres service; locally these run against
the dev database.
"""

from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

_ANALYSIS_ROOT = Path(__file__).resolve().parents[2]
_REPO_ROOT = _ANALYSIS_ROOT.parents[1]
for p in (str(_ANALYSIS_ROOT), str(_REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)


def _app_role_url() -> str:
    """URL for the NOBYPASSRLS app role (spectra_app).

    RLS is invisible to superusers — the docker-default `spectra` role is
    SUPERUSER+BYPASSRLS, so isolation MUST be exercised through the app
    role migration 0019 creates. APP_DATABASE_URL wins when set; otherwise
    the credentials in DATABASE_URL are swapped for spectra_app/dev-default.
    """
    explicit = os.getenv("APP_DATABASE_URL")
    if explicit:
        return explicit
    base = os.getenv("DATABASE_URL", "")
    if "@" not in base:
        return base
    scheme, rest = base.split("://", 1)
    host_part = rest.split("@", 1)[1]
    pw = os.getenv("SPECTRA_APP_DB_PASSWORD", "spectra_app")
    return f"{scheme}://spectra_app:{pw}@{host_part}"


DATABASE_URL = _app_role_url()
pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        "postgresql" not in DATABASE_URL,
        reason="RLS tenant isolation is a Postgres feature (no RLS on SQLite)",
    ),
]


@pytest.fixture(scope="module")
def pg():
    engine = create_engine(DATABASE_URL)
    Session = sessionmaker(bind=engine)
    yield Session
    engine.dispose()


@pytest.fixture()
def two_orgs(pg):
    """Two throwaway orgs, each with one pvd_tools and one cmp_tools row,
    created under admin tenancy. Cleaned up afterwards."""
    from services.shared.tenancy.session import set_session_tenant

    ids = {"a": str(uuid.uuid4()), "b": str(uuid.uuid4())}
    rows = []
    s = pg()
    try:
        set_session_tenant(s, "admin")
        for key, org in ids.items():
            s.execute(
                text(
                    "INSERT INTO organizations (id, name, slug, created_at, updated_at) "
                    "VALUES (:id, :n, :slug, now(), now())"
                ),
                {"id": org, "n": f"iso-test-{key}-{org[:8]}", "slug": f"iso-{key}-{org[:8]}"},
            )
            r1 = s.execute(
                text(
                    "INSERT INTO pvd_tools (name, oem, model, tool_type, organization_id, created_at, updated_at) "
                    "VALUES (:n, 'iso', 'iso', 'POLISHER', :o, now(), now()) RETURNING id"
                ),
                {"n": f"PVD-{key}-{org[:8]}", "o": org},
            ).scalar()
            r2 = s.execute(
                text(
                    "INSERT INTO cmp_tools (name, oem, model, tool_type, is_active, organization_id, created_at, updated_at) "
                    "VALUES (:n, 'iso', 'iso', 'POLISHER', true, :o, now(), now()) RETURNING id"
                ),
                {"n": f"CMP-{key}-{org[:8]}", "o": org},
            ).scalar()
            rows.append((r1, r2))
            # Phase 2.2b families (org column renamed to organization_id +
            # RLS in migration 0020) — one representative table per family.
            s.execute(
                text(
                    "INSERT INTO cvd_process_modes (id, name, pressure_mode, energy_mode, "
                    "reactor_type, chemistry_type, organization_id) VALUES (gen_random_uuid(), "
                    ":n, 'APCVD', 'thermal', 'cold_wall', 'MOCVD', :o)"
                ),
                {"n": f"CVDPM-{key}-{org[:8]}", "o": org},
            )
            s.execute(
                text(
                    "INSERT INTO diffusion_furnaces (id, name, furnace_type, "
                    "num_temperature_zones, max_wafer_capacity, max_temperature_c, "
                    "supported_dopants, supported_sources, supported_ambients, is_active, "
                    "organization_id) VALUES (gen_random_uuid(), :n, 'horizontal', 3, 25, "
                    "1200, '[]', '[]', '[]', true, :o)"
                ),
                {"n": f"DIFF-{key}-{org[:8]}", "o": org},
            )
            s.execute(
                text(
                    "INSERT INTO oxidation_furnaces (id, name, furnace_type, "
                    "max_temperature_c, max_wafer_capacity, organization_id) "
                    "VALUES (gen_random_uuid(), :n, 'horizontal_tube', 1200, 25, :o)"
                ),
                {"n": f"OXI-{key}-{org[:8]}", "o": org},
            )
        s.commit()
        yield ids
    finally:
        set_session_tenant(s, "admin")
        for key, org in ids.items():
            s.execute(text("DELETE FROM pvd_tools WHERE organization_id = :o"), {"o": org})
            s.execute(text("DELETE FROM cmp_tools WHERE organization_id = :o"), {"o": org})
            s.execute(text("DELETE FROM cvd_process_modes WHERE organization_id = :o"), {"o": org})
            s.execute(text("DELETE FROM diffusion_furnaces WHERE organization_id = :o"), {"o": org})
            s.execute(text("DELETE FROM oxidation_furnaces WHERE organization_id = :o"), {"o": org})
            s.execute(text("DELETE FROM organizations WHERE id = :o"), {"o": org})
        s.commit()
        s.close()


def _tenant_session(pg, org_id: str):
    from services.shared.tenancy.session import set_session_tenant

    s = pg()
    set_session_tenant(s, org_id)
    return s


class TestPVDIsolation:
    def test_org_a_cannot_read_org_b(self, pg, two_orgs):
        sa_ = _tenant_session(pg, two_orgs["a"])
        try:
            names = [
                r[0]
                for r in sa_.execute(text("SELECT name FROM pvd_tools WHERE name LIKE 'PVD-%'"))
            ]
            assert any(two_orgs["a"][:8] in n for n in names), "own rows visible"
            assert not any(
                two_orgs["b"][:8] in n for n in names
            ), "org B rows LEAKED into org A session"
        finally:
            sa_.rollback()
            sa_.close()

    def test_cross_org_write_rejected(self, pg, two_orgs):
        sa_ = _tenant_session(pg, two_orgs["a"])
        try:
            with pytest.raises(Exception, match="row-level security|violates"):
                sa_.execute(
                    text(
                        "INSERT INTO pvd_tools (name, oem, model, tool_type, organization_id, created_at, updated_at) "
                        "VALUES ('sneaky', 'iso', 'iso', 'POLISHER', :o, now(), now())"
                    ),
                    {"o": two_orgs["b"]},
                )
                sa_.commit()
        finally:
            sa_.rollback()
            sa_.close()


class TestCMPIsolation:
    def test_org_a_cannot_read_org_b(self, pg, two_orgs):
        sa_ = _tenant_session(pg, two_orgs["a"])
        try:
            names = [
                r[0]
                for r in sa_.execute(text("SELECT name FROM cmp_tools WHERE name LIKE 'CMP-%'"))
            ]
            assert any(two_orgs["a"][:8] in n for n in names)
            assert not any(two_orgs["b"][:8] in n for n in names), "cmp leak"
        finally:
            sa_.rollback()
            sa_.close()

    def test_no_guc_sees_nothing(self, pg, two_orgs):
        """Fail-closed: a session with no tenant GUC set gets zero rows."""
        s = pg()
        try:
            n = s.execute(text("SELECT count(*) FROM cmp_tools WHERE name LIKE 'CMP-%'")).scalar()
            assert n == 0, f"unscoped session saw {n} rows — RLS not fail-closed"
        finally:
            s.rollback()
            s.close()


class TestRenamedFamiliesIsolation:
    """cvd/diffusion/oxidation — org column renamed + RLS in migration 0020."""

    @pytest.mark.parametrize(
        "table,prefix",
        [
            ("cvd_process_modes", "CVDPM"),
            ("diffusion_furnaces", "DIFF"),
            ("oxidation_furnaces", "OXI"),
        ],
    )
    def test_org_a_cannot_read_org_b(self, pg, two_orgs, table, prefix):
        sa_ = _tenant_session(pg, two_orgs["a"])
        try:
            names = [
                r[0]
                for r in sa_.execute(text(f"SELECT name FROM {table} WHERE name LIKE '{prefix}-%'"))
            ]
            assert any(two_orgs["a"][:8] in n for n in names), f"{table}: own rows missing"
            assert not any(two_orgs["b"][:8] in n for n in names), f"{table}: org B rows LEAKED"
        finally:
            sa_.rollback()
            sa_.close()
