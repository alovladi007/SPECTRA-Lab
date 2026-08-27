"""Account lockout on repeated failed logins (Phase 7c hardening).

The per-IP rate limiter throttles one client; the lockout stops a
distributed guesser grinding a single account. Keyed on the submitted
email whether or not it exists (no enumeration oracle).
"""

from __future__ import annotations

import pytest

from services.lims.tests.conftest import *  # noqa: F401,F403


@pytest.fixture(autouse=True)
def _isolate_throttles(monkeypatch):
    """Fresh lockout store per test + a threshold small enough to hit
    without tripping the separate per-IP rate limit (5/min)."""
    from services.shared.auth import lockout
    from services.shared.middleware.rate_limit import limiter

    monkeypatch.setenv("LOCKOUT_THRESHOLD", "3")
    lockout.reset_store_for_tests()
    limiter.reset()
    yield
    lockout.reset_store_for_tests()


def _login(client, email, password):
    return client.post("/api/auth/login", data={"username": email, "password": password})


def test_lockout_after_threshold_failures(lims_client, engineer_user):
    for _ in range(3):
        assert _login(lims_client, engineer_user.email, "wrong-guess").status_code == 401
    from services.shared.middleware.rate_limit import limiter

    limiter.reset()  # isolate the lockout from the IP rate limit
    r = _login(lims_client, engineer_user.email, "wrong-guess")
    assert r.status_code == 423


def test_lockout_rejects_even_correct_password(lims_client, engineer_user):
    for _ in range(3):
        _login(lims_client, engineer_user.email, "wrong-guess")
    from services.shared.middleware.rate_limit import limiter

    limiter.reset()
    r = _login(lims_client, engineer_user.email, "eng123")
    assert r.status_code == 423


def test_success_resets_counter(lims_client, engineer_user):
    for _ in range(2):
        _login(lims_client, engineer_user.email, "wrong-guess")
    assert _login(lims_client, engineer_user.email, "eng123").status_code == 200
    # Counter cleared: two more failures don't lock (2 < threshold 3).
    from services.shared.middleware.rate_limit import limiter

    limiter.reset()
    for _ in range(2):
        assert _login(lims_client, engineer_user.email, "wrong-guess").status_code == 401


def test_ghost_email_locks_identically(lims_client):
    """Nonexistent accounts lock the same way — no enumeration oracle."""
    for _ in range(3):
        assert _login(lims_client, "ghost@nowhere.example", "whatever").status_code == 401
    from services.shared.middleware.rate_limit import limiter

    limiter.reset()
    r = _login(lims_client, "ghost@nowhere.example", "whatever")
    assert r.status_code == 423


def test_lockout_scoped_per_email(lims_client, engineer_user, viewer_user):
    for _ in range(3):
        _login(lims_client, engineer_user.email, "wrong-guess")
    from services.shared.middleware.rate_limit import limiter

    limiter.reset()
    # A different account is unaffected.
    assert _login(lims_client, viewer_user.email, "view123").status_code == 200
