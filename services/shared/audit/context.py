"""Request/task context for audit logging — contextvar plumbing.

The audit listener (see listener.py) needs to know "who made this
mutation, from what request, in what org" at the moment the listener
fires. That information lives on the HTTP request (FastAPI populates
it via `get_current_user`) or on a Celery task envelope (we'd
explicitly set it from the task entrypoint).

`contextvars` is the right primitive for both: unlike threadlocals,
contextvars propagate correctly through `asyncio.gather`, FastAPI
BackgroundTasks, and Celery's async hooks.
"""

from __future__ import annotations

import contextvars
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator, Optional
from uuid import UUID


@dataclass(frozen=True)
class AuditContext:
    """Per-request / per-task context attached to audit rows.

    `user_id` and `organization_id` are typed as UUID instances rather
    than strings so the consumer (SQLAlchemy AuditLog columns) can
    receive them directly without round-tripping through str().

    Fields default to None so the dataclass is constructable from
    partial information — e.g. a Celery task that has org_id but no
    HTTP context can still pass a context with just `organization_id`
    set.
    """

    user_id: Optional[UUID] = None
    organization_id: Optional[UUID] = None
    method: Optional[str] = None
    path: Optional[str] = None
    ip_address: Optional[str] = None
    user_agent: Optional[str] = None
    request_id: Optional[str] = None


_audit_context_var: contextvars.ContextVar[Optional[AuditContext]] = contextvars.ContextVar(
    "spectra_audit_context", default=None
)


def get_audit_context() -> Optional[AuditContext]:
    """Return the current audit context, or None if we're outside any.

    Outside-any cases: app startup, scripts, tests that haven't set a
    context, Celery tasks that didn't propagate it. The listener
    handles None by writing the audit row with NULL user/org — the
    mutation is still recorded, just anonymously.
    """
    return _audit_context_var.get()


def set_audit_context(ctx: AuditContext) -> contextvars.Token:
    """Set the audit context for the current async context.

    Returns the Token; pair with `reset_audit_context(token)` in a
    finally block (or use the `audit_context()` context manager).
    """
    return _audit_context_var.set(ctx)


def reset_audit_context(token: contextvars.Token) -> None:
    """Reset to the previous audit context. Pair with set_audit_context."""
    _audit_context_var.reset(token)


@contextmanager
def audit_context(ctx: AuditContext) -> Iterator[AuditContext]:
    """Context manager for ergonomic temporary context binding.

    Example (Celery task):
        with audit_context(AuditContext(user_id=user.id, organization_id=org.id)):
            session.add(...)
            session.commit()
    """
    token = set_audit_context(ctx)
    try:
        yield ctx
    finally:
        reset_audit_context(token)
