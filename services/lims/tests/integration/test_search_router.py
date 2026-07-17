"""Global search endpoint (Phase 6.1) — auth surface.

The data path is Postgres-only by design (ILIKE, ::text casts, and raw-SQL
reads of other services' tables scoped by RLS through get_tenant_db), so it
can't run on the SQLite unit fixtures — it is exercised live against the
dev stack and via the tenant-isolation PG step. What CI can verify here is
the auth boundary: the endpoint must reject anonymous callers before any
SQL runs.
"""

import pytest

pytestmark = pytest.mark.integration


def test_search_requires_auth(lims_client):
    resp = lims_client.get("/api/search", params={"q": "silicon"})
    assert resp.status_code == 401


def test_search_requires_auth_even_for_invalid_query(lims_client):
    # Auth is evaluated before query validation — a 1-char q must not leak
    # a 422 (which would confirm the endpoint exists and parses input for
    # anonymous callers).
    resp = lims_client.get("/api/search", params={"q": "s"})
    assert resp.status_code == 401
