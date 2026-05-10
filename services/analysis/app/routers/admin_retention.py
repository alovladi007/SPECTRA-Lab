"""Admin retention controls (Session 6.2).

Three endpoints, all admin-only:

  GET  /api/v1/admin/retention/status   — dry-run flag + paused flag + policy table
  POST /api/v1/admin/retention/pause    — engage the kill switch
  POST /api/v1/admin/retention/resume   — clear the kill switch

The endpoints don't trigger a sweep on their own — beat owns scheduling.
For ad-hoc purges in admin contexts, queue
``app.tasks.retention.purge_one_policy`` from a CLI / runbook step.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, status

# services/shared on PYTHONPATH (Dockerfile sets it; this is the
# dev-fallback to keep tests + native runs honest).
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent / "shared"))

from db.deps import require_admin  # type: ignore[import-not-found]
from db.models import User  # type: ignore[import-not-found]

from ..tasks.retention import (
    DB_POLICIES,
    S3_POLICIES,
    is_dry_run,
    is_paused,
    set_paused,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/admin/retention", tags=["admin", "retention"])


def _policy_summary():
    return {
        "db": [
            {
                "key": p["key"],
                "table": p["table"],
                "age_days": p["age_days"],
                "timestamp_column": p["timestamp_column"],
            }
            for p in DB_POLICIES
        ],
        "s3": [
            {"key": p["key"], "prefix": p["prefix"], "age_days": p["age_days"]}
            for p in S3_POLICIES
        ],
    }


@router.get("/status")
def get_retention_status(_user: User = Depends(require_admin)):
    """Returns the current dry-run / paused state + the policy table."""
    return {
        "dry_run": is_dry_run(),
        "paused": is_paused(),
        "policies": _policy_summary(),
    }


@router.post("/pause", status_code=status.HTTP_202_ACCEPTED)
def pause_retention(user: User = Depends(require_admin)):
    """Engage the kill switch — every retention beat job will exit early."""
    try:
        set_paused(True)
    except Exception as exc:  # noqa: BLE001
        logger.exception("retention: failed to pause: %s", exc)
        raise HTTPException(status_code=503, detail="retention kill-switch unreachable") from exc
    logger.warning("retention: PAUSED by user %s", getattr(user, "id", "?"))
    return {"paused": True}


@router.post("/resume", status_code=status.HTTP_202_ACCEPTED)
def resume_retention(user: User = Depends(require_admin)):
    """Clear the kill switch — retention beat jobs resume on the next firing."""
    try:
        set_paused(False)
    except Exception as exc:  # noqa: BLE001
        logger.exception("retention: failed to resume: %s", exc)
        raise HTTPException(status_code=503, detail="retention kill-switch unreachable") from exc
    logger.warning("retention: RESUMED by user %s", getattr(user, "id", "?"))
    return {"paused": False}
