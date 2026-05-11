"""Tests for the retention sweep (Session 6.2).

Strategy: build a tiny SQLite database with two tables — one matching
the audit_logs shape (single ``timestamp`` column) and one matching the
telemetry-blob shape (single ``ts`` column) — and exercise the
``_apply_db_policy`` and ``run_retention`` functions directly. We
monkeypatch the ``_build_engine`` helper to hand back the test engine,
and stub ``is_paused`` so no Redis/Celery client is instantiated.

The S3 leg is covered separately — we monkeypatch ``is_enabled`` so the
S3 policies short-circuit, since this file's job is to prove the DB
side does the right thing under each combination of dry_run / paused.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import create_engine, Column, DateTime, Integer, MetaData, String, Table, text
from sqlalchemy.pool import StaticPool

# Importing retention pulls in `celery` (for @shared_task) but does NOT
# instantiate any Celery app. If celery isn't available in the dev env,
# skip the whole module rather than erroring.
celery = pytest.importorskip("celery")

from services.analysis.app.tasks import retention  # noqa: E402

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


@pytest.fixture
def engine():
    """In-memory SQLite with an audit_logs-shaped + telemetry-shaped table."""
    eng = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
        future=True,
    )
    md = MetaData()
    Table(
        "audit_logs",
        md,
        Column("id", Integer, primary_key=True),
        Column("timestamp", DateTime(timezone=True), nullable=False),
        Column("action", String(100)),
    )
    Table(
        "cvd_telemetry",
        md,
        Column("id", Integer, primary_key=True),
        Column("ts", DateTime(timezone=True), nullable=False),
        Column("note", String(100)),
    )
    md.create_all(eng)
    return eng


@pytest.fixture(autouse=True)
def _no_pause_no_s3(monkeypatch, engine):
    """Default test posture: DB engine is the in-memory one, kill-switch off, S3 disabled.

    To make the S3 leg short-circuit cleanly, we strip every env var
    ``ObjectStoreConfig.from_env`` reads. ``is_enabled()`` then returns
    False because no bucket is configured, and ``_apply_s3_policy``
    bails out before instantiating boto3.
    """
    monkeypatch.setattr(retention, "_build_engine", lambda: engine)
    monkeypatch.setattr(retention, "is_paused", lambda: False)
    for key in (
        "OBJECT_STORE_ENABLED",
        "OBJECT_STORE_ENDPOINT",
        "OBJECT_STORE_BUCKET",
        "OBJECT_STORE_REGION",
        "MINIO_ENDPOINT",
        "MINIO_BUCKET",
        "MINIO_ROOT_USER",
        "MINIO_ROOT_PASSWORD",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
    ):
        monkeypatch.delenv(key, raising=False)


def _seed(engine, table: str, ts_col: str, ages_in_days):
    """Insert one row per age (days). Returns total inserted."""
    now = datetime.now(timezone.utc)
    with engine.begin() as conn:
        for age in ages_in_days:
            conn.execute(
                text(f"INSERT INTO {table} ({ts_col}) VALUES (:t)"),
                {"t": now - timedelta(days=age)},
            )
    return len(ages_in_days)


def _count(engine, table):
    with engine.connect() as conn:
        return int(conn.execute(text(f"SELECT COUNT(*) FROM {table}")).scalar())


# ---------------------------------------------------------------------------
# Dry-run path
# ---------------------------------------------------------------------------


def test_dry_run_does_not_delete_old_audit_logs(monkeypatch, engine):
    monkeypatch.setenv("RETENTION_DRY_RUN", "true")
    # 7-year policy: insert one 8-year-old row + one new row.
    _seed(engine, "audit_logs", "timestamp", ages_in_days=[365 * 8, 1])
    assert _count(engine, "audit_logs") == 2

    policy = next(p for p in retention.DB_POLICIES if p["key"] == "audit_logs")
    summary = retention._apply_db_policy(policy)

    assert summary["dry_run"] is True
    assert summary["eligible_rows"] == 1
    assert summary["deleted_rows"] == 0
    # No rows actually removed.
    assert _count(engine, "audit_logs") == 2


def test_dry_run_default_when_env_unset(monkeypatch, engine):
    monkeypatch.delenv("RETENTION_DRY_RUN", raising=False)
    assert retention.is_dry_run() is True


def test_dry_run_only_disabled_by_literal_false(monkeypatch):
    # Anything that doesn't normalize to "false" should leave dry-run on.
    for value in ("0", "no", "off", "yes", "1", "true", "", "  "):
        monkeypatch.setenv("RETENTION_DRY_RUN", value)
        assert retention.is_dry_run() is True, f"value {value!r} should leave dry-run engaged"
    # Case-insensitive + whitespace-stripped match for "false".
    for value in ("false", "FALSE", "False", " false ", "FALSE\t"):
        monkeypatch.setenv("RETENTION_DRY_RUN", value)
        assert retention.is_dry_run() is False, f"value {value!r} should disable dry-run"


# ---------------------------------------------------------------------------
# Apply path
# ---------------------------------------------------------------------------


def test_apply_deletes_only_eligible_rows(monkeypatch, engine):
    monkeypatch.setenv("RETENTION_DRY_RUN", "false")

    # 1-year telemetry policy: insert 4 rows at varied ages.
    # 400d & 800d → eligible.  100d & 1d → preserved.
    _seed(engine, "cvd_telemetry", "ts", ages_in_days=[800, 400, 100, 1])
    assert _count(engine, "cvd_telemetry") == 4

    policy = next(p for p in retention.DB_POLICIES if p["key"] == "cvd_telemetry")
    summary = retention._apply_db_policy(policy)

    assert summary["dry_run"] is False
    assert summary["eligible_rows"] == 2
    assert summary["deleted_rows"] == 2
    assert _count(engine, "cvd_telemetry") == 2


def test_apply_with_no_eligible_rows_is_a_no_op(monkeypatch, engine):
    monkeypatch.setenv("RETENTION_DRY_RUN", "false")
    _seed(engine, "cvd_telemetry", "ts", ages_in_days=[1, 2, 30])
    assert _count(engine, "cvd_telemetry") == 3

    policy = next(p for p in retention.DB_POLICIES if p["key"] == "cvd_telemetry")
    summary = retention._apply_db_policy(policy)

    assert summary["eligible_rows"] == 0
    assert summary["deleted_rows"] == 0
    assert _count(engine, "cvd_telemetry") == 3


# ---------------------------------------------------------------------------
# Kill switch
# ---------------------------------------------------------------------------


def test_run_retention_short_circuits_when_paused(monkeypatch, engine):
    monkeypatch.setenv("RETENTION_DRY_RUN", "false")
    monkeypatch.setattr(retention, "is_paused", lambda: True)
    _seed(engine, "audit_logs", "timestamp", ages_in_days=[365 * 10])
    pre = _count(engine, "audit_logs")

    result = retention.run_retention()

    assert result["status"] == "paused"
    assert result["results"] == []
    # Nothing should have been deleted.
    assert _count(engine, "audit_logs") == pre


# ---------------------------------------------------------------------------
# run_retention end-to-end (DB side)
# ---------------------------------------------------------------------------


def test_run_retention_applies_db_policies_only(monkeypatch, engine):
    """run_retention should iterate DB policies + S3 policies, but with S3
    disabled by the autouse fixture, only DB policies should affect anything."""
    monkeypatch.setenv("RETENTION_DRY_RUN", "false")
    _seed(engine, "audit_logs", "timestamp", ages_in_days=[365 * 8])  # 1 eligible
    _seed(engine, "cvd_telemetry", "ts", ages_in_days=[400, 30])  # 1 eligible / 1 not

    result = retention.run_retention()

    assert result["status"] == "applied"
    by_policy = {r["policy"]: r for r in result["results"] if "error" not in r}
    assert by_policy["audit_logs"]["deleted_rows"] == 1
    assert by_policy["cvd_telemetry"]["deleted_rows"] == 1
    # S3 policies should be present in the report but report 0 because
    # is_enabled() was stubbed to False.
    s3_keys = {
        r["policy"] for r in result["results"] if r.get("prefix") is not None or "prefix" in r
    }
    assert {"telemetry_blobs", "exports"}.issubset(s3_keys)
    for r in result["results"]:
        if "prefix" in r:
            assert r["deleted_objects"] == 0
            assert r["eligible_objects"] == 0


def test_run_retention_with_only_filter(monkeypatch, engine):
    """``only`` selects a single policy."""
    monkeypatch.setenv("RETENTION_DRY_RUN", "false")
    _seed(engine, "audit_logs", "timestamp", ages_in_days=[365 * 9])
    _seed(engine, "cvd_telemetry", "ts", ages_in_days=[400])

    result = retention.run_retention(only="audit_logs")

    affected = [r for r in result["results"] if "error" not in r and "table" in r]
    assert len(affected) == 1
    assert affected[0]["policy"] == "audit_logs"
    # cvd_telemetry row untouched.
    assert _count(engine, "cvd_telemetry") == 1


# ---------------------------------------------------------------------------
# Schema sanity
# ---------------------------------------------------------------------------


def test_db_policies_table_is_well_formed():
    """Every policy must have the four required keys, sane defaults."""
    for policy in retention.DB_POLICIES:
        assert {"key", "table", "age_days", "timestamp_column"} <= policy.keys()
        assert policy["age_days"] > 0
    for policy in retention.S3_POLICIES:
        assert {"key", "prefix", "age_days"} <= policy.keys()
        assert policy["prefix"].endswith("/")
        assert policy["age_days"] > 0
