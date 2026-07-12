"""Unit tests: the DB-backed JobStore (Phase 1.2, table pc_jobs).

The pc API and its Celery worker are separate processes; only shared storage
lets /api/v1/jobs reflect a worker's progress writes. These tests exercise
the DB backend against SQLite (same fixture pattern as the equipment tests:
migration 0016's RLS portion short-circuits off-Postgres, so
Base.metadata.create_all is enough) and prove the cross-process semantics by
using two independent sessions against the same engine.

Backend selection contract is covered too: PC_JOBSTORE_BACKEND forces a
backend; the default follows DATABASE_URL's presence.
"""

from __future__ import annotations

import sys
import uuid
from pathlib import Path
from typing import Iterator

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

_PC_ROOT = Path(__file__).resolve().parents[2]
_REPO_ROOT = _PC_ROOT.parents[1]
for p in (str(_PC_ROOT), str(_REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from app.models.job import (  # noqa: E402
    Job,
    JobStatus,
    JobStore,
    JobType,
    ProcessJobRecord,
)
from services.shared.db.base import Base  # noqa: E402

ORG_A = str(uuid.uuid4())
ORG_B = str(uuid.uuid4())


@pytest.fixture()
def db_store(monkeypatch) -> Iterator[type[JobStore]]:
    """JobStore forced onto the DB backend, bound to a fresh SQLite engine."""
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    factory = sessionmaker(autocommit=False, autoflush=False, bind=engine, expire_on_commit=False)
    monkeypatch.setenv("PC_JOBSTORE_BACKEND", "db")
    JobStore.configure(session_factory=factory)
    try:
        yield JobStore
    finally:
        JobStore.configure(session_factory=None)
        Base.metadata.drop_all(bind=engine)


def _mk_job(org: str = ORG_A, job_type: JobType = JobType.ION_IMPLANT) -> Job:
    return Job(
        id=str(uuid.uuid4()),
        run_id=str(uuid.uuid4()),
        org_id=org,
        job_type=job_type,
        user_id="user-1",
        recipe_data={"species": "B", "energy_kev": 30},
    )


class TestDbBackedStore:
    def test_create_then_get_round_trips(self, db_store):
        job = _mk_job()
        db_store.create_job(job)

        got = db_store.get_job(job.id)
        assert got is not None
        assert got.run_id == job.run_id
        assert got.org_id == ORG_A
        assert got.job_type == JobType.ION_IMPLANT
        assert got.status == JobStatus.QUEUED
        assert got.recipe_data == {"species": "B", "energy_kev": 30}

    def test_get_by_run_id(self, db_store):
        job = _mk_job()
        db_store.create_job(job)
        assert db_store.get_job_by_run_id(job.run_id).id == job.id
        assert db_store.get_job_by_run_id("nope") is None

    def test_update_visible_to_a_second_reader(self, db_store):
        """The worker-writes / API-reads flow: progress written through one
        code path must be visible to any later reader."""
        job = _mk_job()
        db_store.create_job(job)

        db_store.update_job(
            job.id, status=JobStatus.RUNNING, progress=42.0, current_step="Implanting"
        )

        seen = db_store.get_job(job.id)
        assert seen.status == JobStatus.RUNNING
        assert seen.progress == 42.0
        assert seen.current_step == "Implanting"

    def test_update_unknown_job_returns_none(self, db_store):
        assert db_store.update_job("missing", status=JobStatus.FAILED) is None

    def test_update_ignores_unknown_fields(self, db_store):
        job = _mk_job()
        db_store.create_job(job)
        got = db_store.update_job(job.id, not_a_field="x", progress=10.0)
        assert got.progress == 10.0

    def test_list_and_count_filter_by_org_type_status(self, db_store):
        a1 = _mk_job(ORG_A, JobType.ION_IMPLANT)
        a2 = _mk_job(ORG_A, JobType.RTP)
        b1 = _mk_job(ORG_B, JobType.ION_IMPLANT)
        for j in (a1, a2, b1):
            db_store.create_job(j)
        db_store.update_job(a2.id, status=JobStatus.RUNNING)

        assert db_store.count_jobs(org_id=ORG_A) == 2
        assert db_store.count_jobs(org_id=ORG_B) == 1
        assert db_store.count_jobs(org_id=ORG_A, job_type=JobType.RTP) == 1
        assert db_store.count_jobs(org_id=ORG_A, status=JobStatus.RUNNING) == 1

        ids = {j.id for j in db_store.list_jobs(org_id=ORG_A)}
        assert ids == {a1.id, a2.id}

    def test_jobs_survive_a_store_reconfigure(self, db_store):
        """Restart semantics: state lives in the DB, not the store object."""
        job = _mk_job()
        db_store.create_job(job)
        # Simulate an API restart: nothing in class memory matters.
        db_store._jobs.clear()
        assert db_store.get_job(job.id) is not None


class TestBackendSelection:
    def test_forced_memory_ignores_database_url(self, monkeypatch):
        monkeypatch.setenv("DATABASE_URL", "postgresql://would-explode/")
        monkeypatch.setenv("PC_JOBSTORE_BACKEND", "memory")
        job = _mk_job()
        try:
            JobStore.create_job(job)
            assert JobStore.get_job(job.id) is job  # identity: memory dict
        finally:
            JobStore._jobs.pop(job.id, None)

    def test_default_is_memory_without_database_url(self, monkeypatch):
        monkeypatch.delenv("DATABASE_URL", raising=False)
        monkeypatch.delenv("PC_JOBSTORE_BACKEND", raising=False)
        assert JobStore._use_db() is False

    def test_default_is_db_with_database_url(self, monkeypatch):
        monkeypatch.setenv("DATABASE_URL", "postgresql://x/")
        monkeypatch.delenv("PC_JOBSTORE_BACKEND", raising=False)
        assert JobStore._use_db() is True


def test_record_table_registered_on_shared_base():
    """pc_jobs must be on the canonical shared Base so SQLite fixtures'
    create_all (and future alembic autogen) can see it."""
    assert "pc_jobs" in Base.metadata.tables
    assert ProcessJobRecord.__table__ is Base.metadata.tables["pc_jobs"]
