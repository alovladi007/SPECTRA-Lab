"""Audit logging — SQLAlchemy-event-driven row-mutation audit trail.

The platform's `audit_logs` table has existed since migration 0005, but
until this module shipped, nothing was writing to it — it was a
schema-only feature flagged in the gap analysis as a compliance liability.

This module wires a SQLAlchemy `after_flush` + `before_commit` listener
pair onto the shared Session class. Every ORM INSERT / UPDATE / DELETE
on an audited table produces an `AuditLog` row, captured within the
same transaction as the source mutation (so a rollback wipes the audit
entry alongside the change — "atomic audit").

User / organization / request context is pulled from a `contextvars`
contextvar that the auth dependency (`get_current_user` in
services/shared/db/deps.py) populates after JWT validation. Mutations
made outside a request (Celery tasks, migrations, scripts) get logged
as anonymous mutations with NULL user_id / org_id.

Public API
----------
- `AuditContext` — dataclass carrying user/org/HTTP context.
- `set_audit_context(ctx)` / `reset_audit_context(token)` — explicit
  control for non-request code paths (Celery tasks, tests).
- `audit_context(ctx)` — context manager for ergonomic `with ...:` use.
- `get_audit_context()` — read current context, returns None outside any.
- `install_audit_listeners(SessionClass)` — wire the SQLAlchemy events.
  Called once from `services/shared/db/base.py` at session-factory init.
- `EXCLUDED_TABLES` — set of high-volume tables we don't audit
  (telemetry, SPC points, the audit log itself).

Why not a FastAPI HTTP-middleware-only approach
-----------------------------------------------
HTTP middleware can log requests but can't distinguish between "this
endpoint mutated nothing" and "this endpoint mutated 7 rows in 3
different tables." A SQLAlchemy-level listener gives row-level
granularity that compliance frameworks (21 CFR Part 11, IATF 16949)
need. The HTTP context (method/path/ip) is *added* on top of the
SQLAlchemy capture, not the primary signal.
"""

from .config import EXCLUDED_TABLES
from .context import (
    AuditContext,
    audit_context,
    get_audit_context,
    reset_audit_context,
    set_audit_context,
)
from .listener import install_audit_listeners

__all__ = [
    "AuditContext",
    "EXCLUDED_TABLES",
    "audit_context",
    "get_audit_context",
    "install_audit_listeners",
    "reset_audit_context",
    "set_audit_context",
]
