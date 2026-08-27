"""Pytest fixtures local to LIMS service tests.

This conftest re-exports the shared fixtures from
services/shared/tests/conftest.py (db_engine, db_session, org1, org2,
admin_user/pi_user/engineer_user/etc., admin_token/pi_token/engineer_token/etc.)
because pytest only auto-discovers conftests on the path of the test
file. Re-exporting via wildcard import is the simplest pattern that
keeps fixture definitions DRY without packaging.

It also adds:
  - lims_client: FastAPI TestClient bound to the LIMS app, with get_db
    overridden to use the in-memory test session.
  - auth_header: helper to convert a token_pair dict into a Bearer
    Authorization header.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

# Re-export shared fixtures so tests in this directory can use them.
# noqa: F401 because these *are* used — pytest collects them by name.
from services.shared.tests.conftest import (  # noqa: F401
    db_engine,
    db_session,
    org1,
    org2,
    admin_user,
    pi_user,
    engineer_user,
    technician_user,
    viewer_user,
    org2_engineer,
    admin_token,
    pi_token,
    engineer_token,
    technician_token,
    viewer_token,
)

from services.lims.app.main import app
from services.shared.db.deps import get_db


@pytest.fixture
def lims_client(db_session: Session) -> TestClient:
    """LIMS TestClient with get_db overridden to the in-memory test session."""

    def _override_get_db():
        try:
            yield db_session
        finally:
            pass  # session lifecycle owned by db_session fixture

    app.dependency_overrides[get_db] = _override_get_db
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.clear()


def _auth_header(token_pair: dict) -> dict:
    """Build the Authorization header from a create_token_pair result."""
    return {"Authorization": f"Bearer {token_pair['access_token']}"}


@pytest.fixture
def auth_header():
    """Helper to convert a token_pair into a Bearer auth header dict."""
    return _auth_header


@pytest.fixture(autouse=True)
def _fresh_login_throttles():
    """Both login throttles live in process-wide stores: the per-IP rate
    limiter (5/min — all TestClient calls share one "IP") and the
    account-lockout counters (Phase 7c). Without a per-test reset, any
    login-heavy test starves LATER tests into 429s/423s depending on
    suite ordering."""
    from services.shared.auth import lockout
    from services.shared.middleware.rate_limit import limiter

    lockout.reset_store_for_tests()
    limiter.reset()
    yield
    lockout.reset_store_for_tests()
