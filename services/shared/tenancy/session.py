"""Postgres GUC plumbing for the tenant-isolation RLS policies.

Every policy installed by migration 0009 reads
`current_setting('spectra.current_org_id', true)` to decide whether
a row is visible. This module is the only place that issues
`SET LOCAL` on the GUC — keeping the call site narrow makes it easy
to audit how tenancy decisions are propagated.

SQLite skip
-----------
The shared test suite runs against SQLite in-memory. SQLite has no
GUC and no RLS. Every function in this module is a no-op when the
session's underlying dialect is not Postgres, so unit tests still
work — they just don't exercise the RLS code path. The Postgres
integration test job (CI) does exercise it.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator, Optional
from uuid import UUID

from sqlalchemy import event, text
from sqlalchemy.orm import Session

# The Postgres custom-GUC name used by every `tenant_isolation` policy.
TENANT_GUC = "spectra.current_org_id"

# A magic GUC value that opts the current session out of tenant
# isolation. Used by:
#   - The login endpoint (which can't know which org a user belongs to
#     until *after* it's looked them up).
#   - Server-controlled admin/cross-org operations.
#   - The migration system itself (so a fresh `alembic upgrade head`
#     against a database with RLS already enabled doesn't get filtered
#     out of its own bootstrap rows).
# The policy SQL checks for this literal string before applying the
# org_id filter.
ADMIN_TENANT_VALUE = "admin"

# Key under which a Session remembers the tenant in force for its request.
#
# `SET LOCAL` is bounded by the transaction, which is what we want for safety —
# but SQLAlchemy releases its connection on commit() and takes a fresh one for
# the next statement. So any endpoint doing `add → commit → refresh` ran the
# refresh in a NEW transaction with no GUC, RLS filtered the just-written row
# out, and the request failed with "Could not refresh instance". That was
# invisible while the app connected as a superuser (RLS bypassed); enforcing
# RLS surfaced the whole class at once.
#
# The value lives on `Session.info` rather than a ContextVar because FastAPI
# runs sync endpoints and sync dependencies in DIFFERENT worker threads: a
# ContextVar set inside the dependency's thread is not visible in the
# endpoint's. The Session instance, by contrast, is the one object shared by
# both. Fail-closed by construction: no key means no GUC, and RLS then returns
# zero rows.
SESSION_TENANT_KEY = "spectra_tenant"


@event.listens_for(Session, "after_begin")
def _reapply_tenant_guc(session, transaction, connection) -> None:  # noqa: ANN001
    """Re-apply the request's tenant GUC to each new transaction."""
    value = session.info.get(SESSION_TENANT_KEY)
    if value is None:
        return
    if connection.dialect.name != "postgresql":
        return
    # `value` only ever reaches here via set_session_tenant(), which has
    # already validated it as a UUID or the admin sentinel.
    connection.exec_driver_sql(f"SET LOCAL {TENANT_GUC} = '{value}'")


def _is_postgres(session: Session) -> bool:
    """Return True iff the session's bind dialect is Postgres."""
    bind = session.get_bind()
    return bind.dialect.name == "postgresql"


def set_session_tenant(session: Session, value: str) -> None:
    """Set the tenant GUC on the active transaction.

    `value` must be either:
      - a stringified org UUID, in which case RLS policies filter to
        rows whose `organization_id` matches, or
      - `ADMIN_TENANT_VALUE`, which opts out of RLS entirely.

    SET LOCAL is scoped to the current transaction, so it's
    automatically reset on commit/rollback. No teardown needed.
    """
    # SET LOCAL doesn't support parameterized arguments, so we have to
    # interpolate the value. Sanitize aggressively *before* the
    # SQLite short-circuit so callers get the same validation
    # contract on both backends — easier to test, harder to
    # accidentally pass garbage that would have failed on Postgres.
    if value != ADMIN_TENANT_VALUE:
        # Validate as UUID — raises ValueError on bad input.
        UUID(value)
    # Remembered for the rest of the request so the GUC survives commits
    # (see _reapply_tenant_guc). Set before the dialect short-circuit so the
    # contract is identical on SQLite.
    session.info[SESSION_TENANT_KEY] = value
    if not _is_postgres(session):
        return
    # Safe: value is now either a UUID's str() form or the literal admin sentinel.
    session.execute(text(f"SET LOCAL {TENANT_GUC} = '{value}'"))


def clear_session_tenant(session: Session) -> None:
    """Reset the tenant GUC to the empty string (fail-closed default).

    With the GUC unset or empty, every RLS-protected table returns
    zero rows, which is the safe default outside of a request scope.
    """
    session.info.pop(SESSION_TENANT_KEY, None)
    if not _is_postgres(session):
        return
    session.execute(text(f"SET LOCAL {TENANT_GUC} = ''"))


@contextmanager
def with_admin_tenancy(session: Session) -> Iterator[Session]:
    """Run a block of code with RLS disabled for `session`.

    Use this sparingly — every admin-mode call site bypasses the data
    integrity guarantee the rest of the platform leans on. Real call
    sites:
      - Login: looking up a user by email requires reading the `users`
        table across orgs, before we know which org to scope to.
      - Cross-org reporting endpoints (operator dashboards over the
        entire fab, system-administration UIs).
      - Migrations and ops scripts.

    No explicit cleanup — `SET LOCAL` is bounded by the current
    transaction. Whichever way the caller's transaction terminates
    (commit, rollback, abort) the GUC is reset by Postgres
    automatically. Trying to issue a SET LOCAL on an aborted
    transaction in our `finally` block just raises a confusing
    InFailedSqlTransaction error.

    Callers that need the GUC reset *within* an open transaction
    (e.g., admin lookup followed by switch-to-user-org without a
    commit in between) should call `set_session_tenant(session,
    user_org_id)` explicitly after the admin block.
    """
    if not _is_postgres(session):
        yield session
        return

    # The remembered tenant must be restored on the way out. SET LOCAL used to
    # make this self-cleaning (it died with the transaction), but now that the
    # value is re-applied to each new transaction, leaving it as "admin" would
    # silently disable RLS for the REST OF THE REQUEST. Only the contextvar is
    # restored here — deliberately no SQL in `finally`, because issuing
    # SET LOCAL on an aborted transaction raises InFailedSqlTransaction and
    # masks the real error.
    previous = session.info.get(SESSION_TENANT_KEY)
    set_session_tenant(session, ADMIN_TENANT_VALUE)
    try:
        yield session
    finally:
        if previous is None:
            session.info.pop(SESSION_TENANT_KEY, None)
        else:
            session.info[SESSION_TENANT_KEY] = previous
