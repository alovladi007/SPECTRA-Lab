"""SQLAlchemy event listener that writes AuditLog rows on every mutation.

The shape of the audit pipeline:

    session.add(thing) | thing.x = ... | session.delete(thing)
                            v
                  session.flush()  (or session.commit() -> implicit flush)
                            v
                    after_flush(session)   ← we run here
                            v
                  for each mutated object on the session:
                    build a row dict, then
                    session.execute(insert(AuditLog).values(...))
                            v
                  rows land in the same transaction as the source
                  mutations — atomic audit, rollback wipes both.

Why use `session.execute(insert(...))` instead of `session.add(AuditLog(...))`?

    The SQLAlchemy commit lifecycle is:
        1. before_commit
        2. flush()  →  after_flush  →  after_flush_postexec
        3. transaction.commit()

    `before_commit` fires BEFORE the flush, so by then we don't yet
    know what's in `session.{new,dirty,deleted}`. `after_flush` is
    where we can read the unit-of-work state, but at that point the
    flush has already run — adding new ORM objects to the session
    means they'll only be persisted on the *next* flush, which may
    never come if the user is committing.

    Using `session.execute(insert(AuditLog).values(rows))` writes the
    audit rows directly via core SQL on the same connection that's
    holding the open transaction. They land in the DB immediately
    and atomically with the source mutations, and we sidestep the
    ORM-level "object added after flush" pitfalls entirely.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional
from uuid import UUID

from sqlalchemy import event, insert
from sqlalchemy import inspect as sa_inspect
from sqlalchemy.orm import Session

from .config import EXCLUDED_TABLES
from .context import get_audit_context

logger = logging.getLogger(__name__)


def _uuid_or_none(value: Any) -> Optional[UUID]:
    """AuditLog.resource_id is a UUID column, but not every audited table
    has a UUID primary key (pc_jobs uses Celery-task-style string ids).
    A non-UUID id must NOT poison the audit insert — that would roll back
    the business transaction it piggybacks on. The full id is always
    preserved in details.snapshot/diff regardless."""
    if value is None:
        return None
    try:
        return UUID(str(value))
    except (ValueError, AttributeError, TypeError):
        return None


def _serialize(value: Any) -> Any:
    """Coerce a SQLAlchemy column value to a JSON-safe scalar.

    JSONB can hold most things directly, but Python objects like
    Decimal, UUID, datetime, Enum need string coercion to round-trip
    cleanly through Postgres JSONB and back.
    """
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


# Record a rotation without storing either credential in the audit table.
_REDACTED = frozenset(
    {
        "password",
        "hashed_password",
        "password_hash",
        "token_hash",
        "refresh_jti",
        "access_token",
        "refresh_token",
        "api_key",
        "client_secret",
        "secret_key",
    }
)


def _audit_value(key: str, value: Any) -> Any:
    if key.lower() in _REDACTED:
        return "[redacted]"
    if isinstance(value, (dict, list, tuple)):

        def clean(item):
            if isinstance(item, dict):
                return {
                    k: "[redacted]" if str(k).lower() in _REDACTED else clean(v)
                    for k, v in item.items()
                }
            if isinstance(item, (list, tuple)):
                return [clean(v) for v in item]
            return item

        value = clean(value)
    return _serialize(value)


def _column_diff(obj: Any) -> Dict[str, Dict[str, Any]]:
    """Return {column: {before, after}} for changed columns of `obj`.

    Empty dict for objects with no detectable column changes (which
    can happen on `session.dirty` when only a relationship was touched
    but the FK is unchanged).
    """
    state = sa_inspect(obj)
    diff: Dict[str, Dict[str, Any]] = {}
    # Never traverse lazy relationships from after_flush. Doing so can
    # rehydrate a just-inserted child before its identity has been registered.
    for attr in state.mapper.column_attrs:
        try:
            hist = state.attrs[attr.key].history
        except Exception:  # noqa: BLE001 — defensive; never fail mutation flow
            continue
        if not (hist.added or hist.deleted):
            continue
        diff[attr.key] = {
            "before": _audit_value(attr.key, hist.deleted[0]) if hist.deleted else None,
            "after": _audit_value(attr.key, hist.added[0]) if hist.added else None,
        }
    return diff


def _snapshot_all_columns(obj: Any) -> Dict[str, Any]:
    """Snapshot every column value on `obj` — used for INSERT / DELETE."""
    state = sa_inspect(obj)
    return {
        attr.key: _audit_value(attr.key, getattr(obj, attr.key, None))
        for attr in state.mapper.column_attrs
    }


def _build_row(obj: Any, action: str, ctx: Any) -> Optional[Dict[str, Any]]:
    """Build the AuditLog kwargs for one mutation, or None to skip."""
    table = getattr(obj, "__tablename__", None)
    if table is None or table in EXCLUDED_TABLES:
        return None

    # Use ORM diff for updates (the interesting case); use full
    # snapshot for inserts/deletes so the audit row preserves the
    # exact row state.
    if action == "update":
        diff = _column_diff(obj)
        if not diff:
            # Nothing actually changed — session.dirty can include
            # objects whose only "change" is a relationship touch.
            return None
        details: Dict[str, Any] = {"diff": diff}
    else:
        details = {"snapshot": _snapshot_all_columns(obj)}

    # audit_logs.organization_id is NOT NULL. Inside a request the audit
    # context provides it; outside one (Celery workers, background writers
    # like the pc JobStore) derive it from the mutated row itself — the org
    # the row belongs to IS the org the mutation happened in. If neither
    # source has one, skip the audit row rather than poisoning the business
    # transaction with a guaranteed constraint violation.
    org_id = (ctx.organization_id if ctx else None) or _uuid_or_none(
        getattr(obj, "organization_id", None) or getattr(obj, "org_id", None)
    )
    if org_id is None:
        logger.debug("audit: skipping %s on org-less table %s (no request ctx)", action, table)
        return None

    return {
        "action": f"{action}:{table}",
        "resource_type": table,
        "resource_id": _uuid_or_none(getattr(obj, "id", None)),
        "details": details,
        # Context fields — NULL outside a request (org derived above).
        "user_id": ctx.user_id if ctx else None,
        "organization_id": org_id,
        "method": ctx.method if ctx else None,
        "path": ctx.path if ctx else None,
        "ip_address": ctx.ip_address if ctx else None,
        "user_agent": ctx.user_agent if ctx else None,
    }


def _after_flush(session: Session, flush_context: Any) -> None:
    """Collect mutations from the just-flushed unit of work and write
    one AuditLog row per (object, action) via core SQL on the same
    transaction.

    SQLAlchemy emits this event after a flush completes but before
    the transaction commits. session.{new,dirty,deleted} hold the
    canonical pending changes; attribute history (the deleted side
    of a diff) is still readable at this point — once the transaction
    closes it's gone.
    """
    # Resolve the request actor ONCE for this flush. Prefer the context
    # stashed on the session itself (set by get_current_user) over the
    # contextvar: FastAPI runs sync dependencies and sync endpoints in
    # SEPARATE threadpool calls, each with its own copied contextvars
    # context, so a contextvar set inside get_current_user does NOT reach
    # the endpoint's commit. The session object, by contrast, is the same
    # instance across the whole request, so session.info survives. The
    # contextvar fallback still serves non-request callers (e.g. seed
    # scripts that wrap work in `with audit_context(...)`).
    ctx = session.info.get("audit_context") or get_audit_context()

    rows: List[Dict[str, Any]] = []

    for obj in session.new:
        row = _build_row(obj, "create", ctx)
        if row is not None:
            rows.append(row)

    for obj in session.dirty:
        if not session.is_modified(obj, include_collections=False):
            continue
        row = _build_row(obj, "update", ctx)
        if row is not None:
            rows.append(row)

    for obj in session.deleted:
        row = _build_row(obj, "delete", ctx)
        if row is not None:
            rows.append(row)

    if not rows:
        return

    # Import inside the function to avoid the circular import that
    # would arise from `db/base.py` -> `audit/listener.py` -> `db/models.py`
    # at module load.
    from services.shared.db.models import AuditLog

    # Write directly via core SQL on the active connection. This bypasses
    # the ORM unit-of-work (so it doesn't re-enter session.new) and the
    # rows land in the same transaction as the source mutations.
    session.execute(insert(AuditLog), rows)


def install_audit_listeners(session_class: type[Session]) -> None:
    """Attach the audit listener to a Session class.

    Called once at session-factory init from services/shared/db/base.py.
    Idempotent — re-registering the same callable on the same class is
    a no-op in SQLAlchemy.
    """
    event.listen(session_class, "after_flush", _after_flush)
    logger.debug("audit listeners installed on %s", session_class)
