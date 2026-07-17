"""Notification producer helper (Phase 6.2).

One call from any worker/task context inserts a Notification row on its own
short-lived session under admin tenancy (workers are server-controlled,
cross-org contexts — the same convention as JobStore). Deliberately
fire-and-forget: a notification must never fail the run that produced it,
so every error is logged and swallowed.
"""

from __future__ import annotations

import logging
from typing import Optional, Union
from uuid import UUID

logger = logging.getLogger(__name__)


def notify_org(
    organization_id: Union[str, UUID],
    *,
    type: str,
    title: str,
    severity: str = "info",
    message: Optional[str] = None,
    user_id: Optional[Union[str, UUID]] = None,
    entity_type: Optional[str] = None,
    entity_id: Optional[str] = None,
) -> bool:
    """Insert one notification; returns True on success, False otherwise."""
    try:
        from services.shared.db.base import SessionLocal
        from services.shared.db.models import Notification
        from services.shared.tenancy import with_admin_tenancy

        db = SessionLocal()
        try:
            with with_admin_tenancy(db):
                db.add(
                    Notification(
                        organization_id=organization_id,
                        user_id=user_id,
                        type=type,
                        severity=severity,
                        title=title,
                        message=message,
                        entity_type=entity_type,
                        entity_id=entity_id,
                    )
                )
                db.commit()
            return True
        finally:
            db.close()
    except Exception as exc:  # noqa: BLE001 — never fail the producing run
        logger.warning("notify_org failed (%s: %s): %s", type, title, exc)
        return False
