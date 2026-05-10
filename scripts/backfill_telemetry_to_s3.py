#!/usr/bin/env python3
"""Migrate large telemetry/blob JSONB rows out of Postgres into the object store.

Session 6.1. Run from the repo root with the same DATABASE_URL and
OBJECT_STORE_* env vars the running services use.

Default mode is dry-run — it scans, reports what it WOULD migrate, and
exits 0. Pass ``--apply`` to actually perform the migration.

What gets migrated:
  - cvd_telemetry rows older than 30 days, grouped per run, written to
    s3://.../telemetry/cvd/<run_id>/<run_id>.json.gz, then the per-row
    JSONB columns are nulled and cvd_runs.telemetry_s3_key is set.
  - diffusion_telemetry, oxidation_telemetry: same pattern with their
    own prefixes.

Idempotent: rows where the parent run already has telemetry_s3_key set
are skipped.

Usage:
    python scripts/backfill_telemetry_to_s3.py            # dry-run (default)
    python scripts/backfill_telemetry_to_s3.py --apply    # actually migrate
    python scripts/backfill_telemetry_to_s3.py --apply --age-days 90
    python scripts/backfill_telemetry_to_s3.py --tables cvd,diffusion

Exit codes:
    0 — success (dry-run or applied)
    1 — runtime error (db / s3 unreachable, partial failure)
    2 — bad CLI args
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import logging
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable, List

# Make services/shared importable so this works without installing the package.
_REPO = Path(__file__).resolve().parent.parent
_SHARED = _REPO / "services" / "shared"
if str(_SHARED) not in sys.path:
    sys.path.insert(0, str(_SHARED))

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("backfill_telemetry_to_s3")


# Tables this script knows how to migrate. Keys map to the run-table
# parent and the FK column on the telemetry table.
TABLES = {
    "cvd": {
        "telemetry_table": "cvd_telemetry",
        "run_fk": "cvd_run_id",
        "run_table": "cvd_runs",
        "blob_columns": ("temperature_zones_c", "gas_flows", "process_data"),
        "s3_prefix": "telemetry/cvd",
    },
    "diffusion": {
        "telemetry_table": "diffusion_telemetry",
        "run_fk": "run_id",
        "run_table": "diffusion_runs",
        "blob_columns": ("zone_temperatures_c", "gas_flows", "extra_metadata"),
        "s3_prefix": "telemetry/diffusion",
    },
    "oxidation": {
        "telemetry_table": "oxidation_telemetry",
        "run_fk": "run_id",
        "run_table": "oxidation_runs",
        "blob_columns": ("zone_setpoints", "uniformity_metrics"),
        "s3_prefix": "telemetry/oxidation",
    },
}


@dataclass
class Plan:
    table: str
    run_id: str
    row_count: int
    s3_key: str


def _build_engine():
    from sqlalchemy import create_engine

    url = os.environ.get("DATABASE_URL")
    if not url:
        raise SystemExit("DATABASE_URL not set; aborting")
    return create_engine(url, pool_pre_ping=True, future=True)


def _scan(engine, table_key: str, cutoff: datetime) -> Iterable[Plan]:
    """Group rows by run_id, return a Plan per run that has rows older than cutoff."""
    from sqlalchemy import text

    spec = TABLES[table_key]
    stmt = text(
        f"""
        SELECT t.{spec['run_fk']} AS run_id, COUNT(*) AS row_count
        FROM {spec['telemetry_table']} t
        JOIN {spec['run_table']} r ON r.id = t.{spec['run_fk']}
        WHERE t.created_at < :cutoff
          AND r.telemetry_s3_key IS NULL
        GROUP BY t.{spec['run_fk']}
        HAVING COUNT(*) > 0
        ORDER BY row_count DESC
        """
    )
    with engine.connect() as conn:
        for row in conn.execute(stmt, {"cutoff": cutoff}):
            run_id = str(row.run_id)
            yield Plan(
                table=table_key,
                run_id=run_id,
                row_count=row.row_count,
                s3_key=f"{spec['s3_prefix']}/{run_id}/{run_id}.json.gz",
            )


def _serialize_run(engine, table_key: str, run_id: str) -> bytes:
    """Read all telemetry rows for one run and return gzipped JSON bytes."""
    from sqlalchemy import text

    spec = TABLES[table_key]
    cols = ["id", "ts", "created_at"] + list(spec["blob_columns"])
    select_cols = ", ".join(cols)
    stmt = text(
        f"""
        SELECT {select_cols}
        FROM {spec['telemetry_table']}
        WHERE {spec['run_fk']} = :run_id
        ORDER BY ts ASC
        """
    )
    rows = []
    with engine.connect() as conn:
        for row in conn.execute(stmt, {"run_id": run_id}):
            d = dict(row._mapping)
            for k, v in list(d.items()):
                if isinstance(v, datetime):
                    d[k] = v.isoformat()
            rows.append(d)
    payload = json.dumps({"run_id": run_id, "table": spec["telemetry_table"], "rows": rows}).encode("utf-8")
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb") as gz:
        gz.write(payload)
    return buf.getvalue()


def _apply(engine, plan: Plan) -> None:
    """Upload + delete + mark."""
    from sqlalchemy import text

    from storage import get_object_store, is_enabled

    if not is_enabled():
        raise RuntimeError(
            "OBJECT_STORE_ENABLED is false (or env missing); refusing to --apply"
        )
    spec = TABLES[plan.table]
    payload = _serialize_run(engine, plan.table, plan.run_id)
    store = get_object_store()
    store.ensure_bucket()
    store.upload_bytes(payload, plan.s3_key, content_type="application/gzip")

    # Single transaction: delete telemetry rows, mark run.
    with engine.begin() as conn:
        conn.execute(
            text(f"DELETE FROM {spec['telemetry_table']} WHERE {spec['run_fk']} = :run_id"),
            {"run_id": plan.run_id},
        )
        conn.execute(
            text(f"UPDATE {spec['run_table']} SET telemetry_s3_key = :key WHERE id = :run_id"),
            {"key": plan.s3_key, "run_id": plan.run_id},
        )
    logger.info("migrated %s run %s (%d rows) → %s", plan.table, plan.run_id, plan.row_count, plan.s3_key)


def main(argv: List[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "--apply",
        action="store_true",
        help="Actually perform the migration. Without this flag, runs in dry-run mode.",
    )
    p.add_argument("--age-days", type=int, default=30, help="Migrate rows older than this (default 30)")
    p.add_argument(
        "--tables",
        type=str,
        default="cvd,diffusion,oxidation",
        help="Comma-separated table keys (default all)",
    )
    args = p.parse_args(argv)

    selected = [t.strip() for t in args.tables.split(",") if t.strip()]
    unknown = [t for t in selected if t not in TABLES]
    if unknown:
        p.error(f"unknown table key(s): {unknown}; pick from {list(TABLES)}")

    cutoff = datetime.now(timezone.utc) - timedelta(days=args.age_days)
    logger.info("backfill cutoff = %s (older rows are eligible)", cutoff.isoformat())

    engine = _build_engine()

    total_runs = 0
    total_rows = 0
    plans: List[Plan] = []
    for table_key in selected:
        for plan in _scan(engine, table_key, cutoff):
            plans.append(plan)
            total_runs += 1
            total_rows += plan.row_count

    if not plans:
        logger.info("nothing eligible — exiting cleanly")
        return 0

    logger.info("plan: %d runs, %d telemetry rows total", total_runs, total_rows)
    for plan in plans[:10]:
        logger.info("  %-10s run=%s rows=%-6d → %s", plan.table, plan.run_id, plan.row_count, plan.s3_key)
    if len(plans) > 10:
        logger.info("  ... %d more", len(plans) - 10)

    if not args.apply:
        logger.info("dry-run — no changes made. Re-run with --apply to migrate.")
        return 0

    failures = 0
    for plan in plans:
        try:
            _apply(engine, plan)
        except Exception as exc:  # noqa: BLE001
            failures += 1
            logger.exception("failed to migrate run %s: %s", plan.run_id, exc)
    if failures:
        logger.error("backfill finished with %d failures", failures)
        return 1
    logger.info("backfill complete: %d runs migrated", len(plans))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
