#!/usr/bin/env python3
"""Verify CVD claim races on a fresh loopback PostgreSQL cluster.

Run `python -m research.tests.check_cvd_claims` in the analysis environment
with local PostgreSQL tools (or SPECTRA_TEST_PG_BIN). No connection arguments.
Only the synchronous DB claim and ownership checks run. No worker, broker,
simulation, or device connection is needed.
"""

from concurrent.futures import Future
from dataclasses import replace
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import tempfile
from threading import Thread, current_thread
from time import monotonic, sleep
from typing import NamedTuple
from unittest.mock import patch
from uuid import UUID, uuid4

from sqlalchemy import create_engine, event, func, select, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session
from sqlalchemy.pool import NullPool

ROOT = Path(__file__).resolve().parents[2]


class Claim(NamedTuple):
    run_id: UUID
    org_id: UUID
    task_id: str


def fixtures(db):
    from app.models.cvd import CVDProcessMode, CVDRecipe, CVDRun, RunStatus
    from services.shared.db.models import Instrument, Organization, User

    def tenant(name, tools):
        org, actor, mode = uuid4(), uuid4(), uuid4()
        db.add(Organization(id=org, name=name, slug=name))
        db.flush()
        db.add(
            User(
                id=actor,
                organization_id=org,
                name=name,
                email=f"{name}@example.invalid",
                role="engineer",
            )
        )
        db.add(
            CVDProcessMode(
                id=mode,
                org_id=org,
                name=name,
                pressure_mode="LPCVD",
                energy_mode="thermal",
                reactor_type="horizontal",
                chemistry_type="standard",
            )
        )
        instruments = {key: uuid4() for key in set(tools)}
        for key, identifier in instruments.items():
            db.add(
                Instrument(
                    id=identifier,
                    organization_id=org,
                    name=key,
                    status="online",
                    vendor="fixture",
                    model="fixture",
                    interface="none",
                )
            )
        db.flush()
        claims = []
        for key in tools:
            claim = Claim(uuid4(), org, str(uuid4()))
            # Distinct recipes ensure the same-instrument test can only be
            # serialized by the instrument lock, never by a shared recipe.
            recipe = uuid4()
            db.add(
                CVDRecipe(
                    id=recipe,
                    org_id=org,
                    name=str(recipe),
                    status="approved",
                    process_mode_id=mode,
                    created_by_id=actor,
                    film_target="Si",
                    thickness_target_nm=1,
                    uniformity_target_pct=1,
                    temperature_profile={},
                    gas_flows={},
                    pressure_setpoints={},
                    recipe_steps=[],
                )
            )
            db.add(
                CVDRun(
                    id=claim.run_id,
                    org_id=org,
                    run_number=str(claim.run_id),
                    instrument_id=instruments[key],
                    operator_id=actor,
                    process_mode_id=mode,
                    cvd_recipe_id=recipe,
                    status=RunStatus.QUEUED,
                    celery_task_id=claim.task_id,
                )
            )
            claims.append(claim)
        return claims

    return (*tenant("alpha", ["one", "two", "two", "three"]), *tenant("beta", ["one"]))


def race(first, contender, table, *, roll_back=False):
    """Hold the first transaction open until PG reports the actual second-session wait."""
    from app.tasks import cvd_tasks as worker

    class RollbackProbe(Exception):
        pass

    outcome = Future()

    def compete():
        try:
            outcome.set_result(worker._claim(*contender))
        except Exception as exc:
            outcome.set_exception(exc)

    other = Thread(target=compete, name="second-db-session")

    def hold_locks(db):
        if current_thread() is other:
            return
        other.start()
        if table is None:
            # A different tenant must return not_found even while the row is locked.
            outcome.result(timeout=8)
            return
        query = text("""
            SELECT query FROM pg_stat_activity
            WHERE datname = current_database() AND usename = current_user
              AND pid <> pg_backend_pid() AND pg_backend_pid() = ANY(pg_blocking_pids(pid))
        """)
        deadline = monotonic() + 8
        while monotonic() < deadline:
            db.execute(text("SELECT pg_stat_clear_snapshot()"))
            blocked = db.scalar(query)
            if blocked:
                assert blocked.startswith(f"SELECT {table}."), "Unexpected lock target"
                if roll_back:
                    db.flush()
                    raise RollbackProbe
                return
            if outcome.done():
                raise AssertionError(f"Contender did not wait for {table}: {outcome.result()}")
            sleep(0.02)
        raise AssertionError(f"No PostgreSQL lock wait observed on {table}")

    # This synchronous hook runs before the first flush. An UPDATE lock from
    # flushing a dirty row must not mask a missing SELECT FOR UPDATE.
    event.listen(Session, "before_commit", hold_locks)
    try:
        try:
            winner = worker._claim(*first)
        except RollbackProbe:
            winner = None
    finally:
        if other.ident is not None:
            other.join(timeout=20)
        event.remove(Session, "before_commit", hold_locks)
    assert other.ident is not None and not other.is_alive()
    assert (winner is None) == roll_back
    return winner, outcome.result(timeout=1)


def verify(claims):
    from app.models.cvd import CVDResult, CVDRun, CVDTelemetry, RunStatus
    from app.tasks import cvd_tasks as worker
    from services.shared.db.models import AuditLog

    duplicate, first, second, retry, foreign = claims
    org = duplicate.org_id
    with worker._transaction(org) as db:
        assert db.execute(
            text("""
            SELECT current_user, rolsuper, rolbypassrls, row_security_active('cvd_runs')
            FROM pg_roles WHERE rolname = current_user
        """)
        ).one() == ("spectra_app", False, False, True)
        assert db.scalar(text("SHOW transaction_isolation")) == "read committed"
        assert db.get(CVDRun, foreign.run_id) is None
        assert db.get(CVDRun, duplicate.run_id).status == RunStatus.QUEUED
        print("PostgreSQL", db.scalar(text("SHOW server_version")), "with CVD row security active")

    wrong = worker._claim(duplicate.run_id, org, str(uuid4()))
    assert wrong["skipped"] and wrong["status"] == "different_task"
    foreign_plan, hidden = race(foreign, foreign._replace(org_id=org), None)
    assert hidden["skipped"] and hidden["status"] == "not_found"
    with worker._transaction(foreign.org_id) as db:
        assert worker._owned_run(db, foreign_plan) is not None
        assert worker._owned_run(db, replace(foreign_plan, org_id=org)) is None
    print("Wrong task rejected and foreign run invisible while locked")

    original, repeated = race(duplicate, duplicate, "cvd_runs")
    assert repeated["skipped"] and repeated["status"] == "running"
    print("Duplicate delivery waited on cvd_runs and skipped the existing claim")

    active, conflict = race(first, second, "instruments")
    assert not conflict["skipped"] and conflict["status"] == "blocked"
    print("Independent runs on one instrument serialized on instruments")

    _, recovered = race(retry, retry, "cvd_runs", roll_back=True)
    with worker._transaction(org) as db:
        assert worker._owned_run(db, foreign_plan) is None
        for plan, claim in ((original, duplicate), (active, first), (recovered, retry)):
            assert isinstance(plan, worker.Simulation)
            assert (plan.run_id, plan.org_id, plan.task_id) == claim
            assert worker._owned_run(db, replace(plan, task_id=str(uuid4()))) is None
            row = worker._owned_run(db, plan)
            assert row is not None and row.start_time is not None and row.end_time is None
            assert row.status == RunStatus.RUNNING and row.error_code is None
            assert (
                db.scalar(
                    select(func.count())
                    .select_from(CVDRun)
                    .where(
                        CVDRun.instrument_id == plan.instrument_id,
                        CVDRun.status == RunStatus.RUNNING,
                    )
                )
                == 1
            )
            assert (
                db.scalar(
                    select(func.count())
                    .select_from(AuditLog)
                    .where(
                        AuditLog.resource_id == plan.run_id, AuditLog.action == "update:cvd_runs"
                    )
                )
                == 1
            )
        blocked = db.get(CVDRun, second.run_id)
        assert blocked.status == RunStatus.BLOCKED and blocked.start_time is None
        assert blocked.error_code == "CVD_SIMULATION_BLOCKED"
        assert blocked.error_message == "This instrument already has a CVD run in progress"
    print("Rolled-back claim recovered with one committed audit record")
    for tenant in (org, foreign.org_id):
        with worker._transaction(tenant) as db:
            for model in (CVDResult, CVDTelemetry):
                assert db.scalar(select(func.count()).select_from(model)) == 0


def main():
    if len(sys.argv) != 1 or not __debug__:
        raise SystemExit("Run without arguments and with Python assertions enabled")
    roots = [str(ROOT), str(ROOT / "services/analysis"), str(ROOT / "services/shared")]
    sys.path[:0] = roots
    from research.tests.local_postgres import local_database

    # No inherited database, Alembic, libpq, Redis or broker settings.
    keep = ("PATH", "HOME", "LANG", "LD_LIBRARY_PATH", "SPECTRA_TEST_PG_BIN")
    env = {key: os.environ[key] for key in keep if key in os.environ}
    env.update(
        PYTHONPATH=os.pathsep.join(roots),
        PYTHONDONTWRITEBYTECODE="1",
        TESTING="true",
        ENVIRONMENT="test",
        SIMULATION_MODE="true",
        CELERY_BROKER_URL="memory://",
        CELERY_RESULT_BACKEND="cache+memory://",
        REDIS_URL="redis://127.0.0.1:1/0",
        JWT_SECRET=secrets.token_hex(32),
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with (
        patch.dict(os.environ, env, clear=True),
        tempfile.TemporaryDirectory(prefix="cvd-claims-") as tmp,
        local_database(tmp, port) as postgres,
    ):
        owner = make_url(postgres)
        assert (owner.host, owner.port, owner.database, owner.username) == (
            "127.0.0.1",
            port,
            "postgres",
            "spectra_test",
        )
        setup = create_engine(owner, poolclass=NullPool)
        with setup.connect() as conn:
            path = Path(conn.scalar(text("SHOW data_directory"))).resolve()
            assert path == (Path(tmp) / "cluster").resolve()
        password = secrets.token_hex(24)
        subprocess.run(
            [sys.executable, "-m", "alembic", "upgrade", "head"],
            check=True,
            cwd=ROOT,
            env=dict(env, ALEMBIC_DATABASE_URL=postgres, SPECTRA_APP_DB_PASSWORD=password),
        )
        app_url = owner.set(username="spectra_app", password=password)
        os.environ.update(
            DATABASE_URL=app_url.render_as_string(hide_password=False),
            PGOPTIONS="-c lock_timeout=15000 -c statement_timeout=18000",
        )
        from services.shared.db.base import get_engine

        engine = get_engine()
        assert engine.url == app_url
        try:
            with Session(setup) as db, db.begin():
                claims = fixtures(db)
            verify(claims)
        finally:
            engine.dispose()
            setup.dispose()
    print("CVD PostgreSQL claim checks passed. No telemetry or results created.")


if __name__ == "__main__":
    main()
