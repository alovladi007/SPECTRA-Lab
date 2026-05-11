"""Data retention and archival jobs (Session 6.2).

Each beat-scheduled job follows the same shape:

  1. Read the policy + the dry-run flag + the kill-switch.
  2. Count the rows / objects that WOULD be affected, log it.
  3. Either delete (apply mode) or return (dry-run / paused).

The "count first, log, then act" pattern makes every nightly run leave a
durable audit-trail line even when nothing happens, so an outage in the
beat scheduler is detectable in metrics + logs without poking at
production.

Policies (defaults, see docs/operations/RETENTION.md for the full table):

  Hot DB:
    - Recipes / runs / results: kept forever (no policy here)
    - Per-row telemetry tables (cvd/diff/ox/implant/rtp_telemetry): 1 year
    - audit_logs: 7 years

  Object store:
    - telemetry/* prefix:  90 days hot tier (then bucket lifecycle deletes)
    - exports/* prefix:    7 days  hot tier (then bucket lifecycle deletes)

The bucket lifecycle in infra/minio/lifecycle.json owns the 90d/7d sweeps
on MinIO/S3. These S3-side jobs exist as a defensive double-sweep AND
because some object-store backends ignore lifecycle policies; when the
lifecycle works, these jobs find nothing.

Glacier transitions (5-year cold tier per the build plan) are NOT
implemented as a Celery job — they're a single bucket-level lifecycle
rule on a real-AWS deployment. See docs/operations/RETENTION.md for the
deferred-work tracker.

Kill switch:
  Redis key ``retention:paused`` set to ``"1"`` makes every job exit
  early with status="paused". Cleared by the admin endpoint.

Dry-run:
  Env var ``RETENTION_DRY_RUN`` (default ``"true"``) is the master
  safety. ONLY ``"false"`` flips it off — anything else (unset, "0",
  "yes", typo) keeps dry-run engaged.
"""

from __future__ import annotations

import logging
import os
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

from celery import shared_task

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------------
# Policy table — single source of truth.
#   key:        unique policy id, used in logs / metrics labels
#   table:      DB table name (None for object-store policies)
#   prefix:     object-store key prefix (None for DB policies)
#   age_days:   minimum age before a row/object is eligible
#   timestamp_column: name of the column to filter on
# ----------------------------------------------------------------------------
DB_POLICIES = (
    {"key": "cvd_telemetry", "table": "cvd_telemetry", "age_days": 365, "timestamp_column": "ts"},
    {
        "key": "diffusion_telemetry",
        "table": "diffusion_telemetry",
        "age_days": 365,
        "timestamp_column": "ts",
    },
    {
        "key": "implant_telemetry",
        "table": "implant_telemetry",
        "age_days": 365,
        "timestamp_column": "ts",
    },
    {"key": "rtp_telemetry", "table": "rtp_telemetry", "age_days": 365, "timestamp_column": "ts"},
    {
        "key": "audit_logs",
        "table": "audit_logs",
        "age_days": 365 * 7,
        "timestamp_column": "timestamp",
    },
)

S3_POLICIES = (
    {"key": "telemetry_blobs", "prefix": "telemetry/", "age_days": 90},
    {"key": "exports", "prefix": "exports/", "age_days": 7},
)


# ----------------------------------------------------------------------------
# Knobs
# ----------------------------------------------------------------------------


def is_dry_run() -> bool:
    """Default-on: only the literal string ``false`` flips it off."""
    raw = os.getenv("RETENTION_DRY_RUN", "true").strip().lower()
    return raw != "false"


def is_paused() -> bool:
    """Honors the kill-switch in Redis. Defaults to *not paused* if Redis is unreachable."""
    try:
        from .celery_app import celery_app

        backend = celery_app.backend
        client = getattr(backend, "client", None)
        if client is None:
            return False
        return bool(client.get("retention:paused"))
    except Exception:  # noqa: BLE001 — kill-switch is best-effort
        logger.warning("retention: kill-switch read failed; treating as not paused")
        return False


def set_paused(paused: bool) -> None:
    """Admin-only writer for the kill switch. Idempotent."""
    from .celery_app import celery_app

    client = celery_app.backend.client
    if paused:
        client.set("retention:paused", "1")
    else:
        client.delete("retention:paused")


# ----------------------------------------------------------------------------
# DB helpers
# ----------------------------------------------------------------------------


def _build_engine():
    """Build a fresh SQLAlchemy engine from DATABASE_URL.

    We don't reuse the FastAPI service's engine because Celery workers
    fork and SQLAlchemy connection pools don't survive fork() cleanly.
    A fresh per-task engine is the defensive default.
    """
    from sqlalchemy import create_engine

    url = os.environ.get("DATABASE_URL")
    if not url:
        raise RuntimeError("DATABASE_URL is not set; retention jobs cannot run")
    return create_engine(url, pool_pre_ping=True, future=True)


def _count_db(engine, table: str, timestamp_col: str, cutoff: datetime) -> int:
    from sqlalchemy import text

    stmt = text(f"SELECT COUNT(*) FROM {table} WHERE {timestamp_col} < :cutoff")
    with engine.connect() as conn:
        return int(conn.execute(stmt, {"cutoff": cutoff}).scalar() or 0)


def _delete_db(engine, table: str, timestamp_col: str, cutoff: datetime) -> int:
    from sqlalchemy import text

    stmt = text(f"DELETE FROM {table} WHERE {timestamp_col} < :cutoff")
    with engine.begin() as conn:
        result = conn.execute(stmt, {"cutoff": cutoff})
        return int(result.rowcount or 0)


def _apply_db_policy(policy: Dict[str, Any]) -> Dict[str, Any]:
    cutoff = datetime.now(timezone.utc) - timedelta(days=policy["age_days"])
    engine = _build_engine()
    eligible = _count_db(engine, policy["table"], policy["timestamp_column"], cutoff)

    summary = {
        "policy": policy["key"],
        "table": policy["table"],
        "cutoff": cutoff.isoformat(),
        "eligible_rows": eligible,
        "deleted_rows": 0,
        "dry_run": is_dry_run(),
    }
    if eligible == 0:
        logger.info(
            "retention: %s — nothing eligible (cutoff=%s)", policy["key"], cutoff.isoformat()
        )
        return summary

    if is_dry_run():
        logger.info(
            "retention: %s — DRY RUN, would delete %d rows older than %s",
            policy["key"],
            eligible,
            cutoff.isoformat(),
        )
        return summary

    deleted = _delete_db(engine, policy["table"], policy["timestamp_column"], cutoff)
    summary["deleted_rows"] = deleted
    logger.warning(
        "retention: %s — deleted %d rows older than %s (eligible was %d)",
        policy["key"],
        deleted,
        cutoff.isoformat(),
        eligible,
    )
    return summary


# ----------------------------------------------------------------------------
# S3 helpers
# ----------------------------------------------------------------------------


def _apply_s3_policy(policy: Dict[str, Any]) -> Dict[str, Any]:
    """Sweep ``s3://bucket/<prefix>`` for objects older than age_days."""
    summary = {
        "policy": policy["key"],
        "prefix": policy["prefix"],
        "age_days": policy["age_days"],
        "eligible_objects": 0,
        "deleted_objects": 0,
        "dry_run": is_dry_run(),
    }
    try:
        from services.shared.storage import get_object_store, is_enabled  # type: ignore
    except ImportError:
        logger.info("retention: %s — object store import unavailable; skipping", policy["key"])
        return summary

    if not is_enabled():
        logger.info("retention: %s — object store disabled, skipping", policy["key"])
        return summary

    cutoff = datetime.now(timezone.utc) - timedelta(days=policy["age_days"])
    store = get_object_store()
    client = store.client()

    eligible_keys = []
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=store.bucket, Prefix=policy["prefix"]):
        for obj in page.get("Contents", []) or []:
            last_modified = obj.get("LastModified")
            if last_modified is not None and last_modified < cutoff:
                eligible_keys.append(obj["Key"])
    summary["eligible_objects"] = len(eligible_keys)

    if not eligible_keys:
        logger.info("retention: %s — no objects older than %s", policy["key"], cutoff.isoformat())
        return summary

    if is_dry_run():
        logger.info(
            "retention: %s — DRY RUN, would delete %d objects older than %s (e.g. %s)",
            policy["key"],
            len(eligible_keys),
            cutoff.isoformat(),
            eligible_keys[0],
        )
        return summary

    # delete_objects accepts up to 1000 keys per call.
    deleted = 0
    for batch_start in range(0, len(eligible_keys), 1000):
        batch = eligible_keys[batch_start : batch_start + 1000]
        client.delete_objects(
            Bucket=store.bucket,
            Delete={"Objects": [{"Key": k} for k in batch], "Quiet": True},
        )
        deleted += len(batch)
    summary["deleted_objects"] = deleted
    logger.warning(
        "retention: %s — deleted %d objects older than %s",
        policy["key"],
        deleted,
        cutoff.isoformat(),
    )
    return summary


# ----------------------------------------------------------------------------
# Core dispatch
# ----------------------------------------------------------------------------


def run_retention(only: Optional[str] = None) -> Dict[str, Any]:
    """Apply every DB + S3 policy. Honors the kill switch.

    ``only`` filters to a single policy key (used by tests).
    """
    if is_paused():
        logger.warning("retention: kill switch engaged — skipping all policies")
        return {"status": "paused", "results": []}

    results = []
    for policy in DB_POLICIES:
        if only and policy["key"] != only:
            continue
        try:
            results.append(_apply_db_policy(policy))
        except Exception as exc:  # noqa: BLE001
            logger.exception("retention: %s failed: %s", policy["key"], exc)
            results.append({"policy": policy["key"], "error": str(exc)})

    for policy in S3_POLICIES:
        if only and policy["key"] != only:
            continue
        try:
            results.append(_apply_s3_policy(policy))
        except Exception as exc:  # noqa: BLE001
            logger.exception("retention: %s failed: %s", policy["key"], exc)
            results.append({"policy": policy["key"], "error": str(exc)})

    status = "applied" if not is_dry_run() else "dry_run"
    logger.info("retention: nightly run complete (%s) — %d policies", status, len(results))
    return {"status": status, "results": results}


# ----------------------------------------------------------------------------
# Beat-scheduled tasks
# ----------------------------------------------------------------------------


@shared_task(name="app.tasks.retention.nightly_retention_sweep")
def nightly_retention_sweep() -> Dict[str, Any]:
    """Single nightly job that walks every policy. Beat schedules this at 02:30 UTC."""
    return run_retention()


@shared_task(name="app.tasks.retention.purge_one_policy")
def purge_one_policy(policy_key: str) -> Dict[str, Any]:
    """Manual trigger for a single policy — useful for ad-hoc admin runs."""
    return run_retention(only=policy_key)
