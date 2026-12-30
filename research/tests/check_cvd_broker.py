#!/usr/bin/env python3
"""Check CVD task delivery through a private Redis instance and one local Celery process.

Run `python -m research.tests.check_cvd_broker --redis /absolute/path/to/redis-server`
with analysis dependencies and PostgreSQL tools available. No connection settings
are accepted. Uses empty, non-executable records in a new cluster and substitutes
only the simulator class, before the worker imports the production app.
"""

import argparse
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import json
import multiprocessing
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import tempfile
from time import monotonic, sleep
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import redis
from sqlalchemy import create_engine, select, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session
from sqlalchemy.pool import NullPool

ROOT = Path(__file__).resolve().parents[2]
TASK = "app.tasks.cvd_tasks.execute_cvd_run"
QUEUE = "cvd_runs"
STAMP = datetime(2000, 1, 1, tzinfo=timezone.utc)


def _restrict_connections(pg_port, redis_port):
    """Fail closed on any attempt to use a default or inherited network service."""
    allowed = (("127.0.0.1", redis_port), ("127.0.0.1", pg_port))

    def local_only(event, args):
        if event == "socket.connect" and args[1] not in allowed:
            raise RuntimeError("Only the disposable PostgreSQL and Redis endpoints are allowed")

    sys.addaudithook(local_only)


@contextmanager
def private_redis(work, binary, port):
    # Loopback only. Check our own server's readiness log before connecting,
    # so a port collision cannot send even a probe to a different broker.
    password = secrets.token_hex(24)
    config = work / "redis.conf"
    config.write_text(
        f"bind 127.0.0.1\nport {port}\nprotected-mode yes\nrequirepass {password}\n"
        'save ""\nappendonly no\n'
    )
    config.chmod(0o600)
    with (work / "redis.log").open("w") as log:
        process = subprocess.Popen([binary, config], cwd=work, stdout=log, stderr=log)
        try:
            deadline = monotonic() + 15
            while "Ready to accept connections" not in (work / "redis.log").read_text():
                if process.poll() is not None or monotonic() > deadline:
                    raise RuntimeError("Private Redis did not start")
                sleep(0.05)
            assert process.poll() is None
            with redis.Redis(
                host="127.0.0.1", port=port, password=password, socket_timeout=5
            ) as client:
                server = client.info("server")
                assert server["process_id"] == process.pid and server["tcp_port"] == port
                assert client.dbsize() == 0
                url = f"redis://:{password}@127.0.0.1:{port}"
                os.environ.update(
                    CELERY_BROKER_URL=url + "/0",
                    CELERY_RESULT_BACKEND=url + "/1",
                    REDIS_URL=url + "/0",
                )
                yield client
        finally:
            process.terminate()
            process.wait(timeout=10)


def _serve_fixture(work, pg_port, run_id, tool_id, recipe_id):
    """Start the actual Celery CLI in a fresh interpreter with no simulator modules."""
    os.chdir(work)
    with (work / "worker.log").open("w") as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
    _restrict_connections(pg_port, make_url(os.environ["CELERY_BROKER_URL"]).port)

    class SoftwareFixture:
        simulation_mode = True
        hardware = None

        def __init__(self, *, tool_id: object, tool_name, material):
            assert tool_id == expected_tool and tool_name == f"CVD-Simulation-{run_id}"
            # Mark every constructor call. Duplicates must not reach this class.
            with (work / "invocations").open("a") as record:
                record.write(str(run_id) + "\n")

        async def initialize_hardware(self):
            return True  # Interface compatibility only. There is no device or model.

        async def set_state(self, state):
            return state.value == "IDLE"

        async def execute_recipe(self, recipe, run_id, record):
            assert run_id == expected_run and recipe["id"] == str(recipe_id)
            for field in (
                "temperature_profile",
                "gas_flows",
                "pressure_profile",
                "plasma_settings",
                "recipe_steps",
            ):
                assert not recipe[field], "Only empty profiles may reach this fixture"
            # Eleven fixed samples exercise a full ten-row flush and a trailing row.
            for index in range(11):
                await record(
                    SimpleNamespace(
                        timestamp=STAMP + timedelta(seconds=index),
                        temperatures={"fixture": index},
                        pressures={},
                        gas_flows={},
                        plasma_parameters={},
                        rotation_speed_rpm=None,
                    )
                )
            return True

        def get_film_thickness(self):
            return 12.5

        def get_uniformity(self):
            return 0.0

    expected_tool, expected_run = tool_id, run_id
    # No filesystem search path for the simulator package. Leave the real
    # worker entry point, registration, claim, writes, audit and retries intact.
    package = ModuleType("app.simulators")
    package.__path__ = []
    thermal = ModuleType("app.simulators.lpcvd_thermal")
    thermal.LPCVDThermalSimulator = SoftwareFixture
    sys.modules[package.__name__] = package
    sys.modules[thermal.__name__] = thermal

    from celery.bin.celery import main as celery_main
    from celery.signals import task_postrun

    @task_postrun.connect(weak=False)
    def observe(task_id, task, state, retval, **kwargs):
        # A reused task ID can return a cached SUCCESS from the result backend.
        # Record both actual executions independently inside the child process.
        with (work / "worker-events.jsonl").open("a") as log:
            log.write(
                json.dumps(
                    {
                        "pid": os.getpid(),
                        "name": task.name,
                        "id": task_id,
                        "state": state,
                        "route": task.request.delivery_info["routing_key"],
                        "result": retval,
                    },
                    default=str,
                )
                + "\n"
            )

    sys.argv = [
        "celery",
        "-A",
        "app.tasks",
        "worker",
        "--pool=solo",
        "--concurrency=1",
        "--queues=" + QUEUE,
        "--hostname=cvd-fixture@localhost",
        "--loglevel=WARNING",
        "--without-gossip",
        "--without-mingle",
        "--without-heartbeat",
    ]
    raise SystemExit(celery_main())


@contextmanager
def fixture_worker(work, pg_port, *ids):
    child = multiprocessing.get_context("spawn").Process(
        target=_serve_fixture, args=(work, pg_port, *ids)
    )
    child.start()

    def receipt(number, task_id):
        path = work / "worker-events.jsonl"
        deadline = monotonic() + 60
        while child.is_alive() and monotonic() < deadline:
            content = path.read_text() if path.exists() else ""
            if content.count("\n") >= number:
                event = json.loads(content.splitlines()[number - 1])
                assert event["pid"] == child.pid and event["state"] == "SUCCESS", event
                assert event["id"] == task_id and event["name"] == TASK
                assert event["route"] == QUEUE
                return event["result"]
            sleep(0.1)
        raise RuntimeError(f"Missing Celery receipt {number} (exit code {child.exitcode})")

    try:
        yield receipt
    except Exception:
        # Print a short diagnostic without the broker or database passwords.
        log = work / "worker.log"
        if log.exists():
            output = log.read_text(errors="replace")[-1500:]
            for key in ("CELERY_BROKER_URL", "DATABASE_URL"):
                output = output.replace(make_url(os.environ[key]).password, "***")
            print(output, file=sys.stderr)
        raise
    finally:
        child.terminate()
        child.join(timeout=12)
        if child.is_alive():
            child.kill()
            child.join(timeout=5)
        child.close()


def verify(work, client, setup, app_url):
    from app.models.cvd import CVDResult, CVDRun, CVDTelemetry, RunStatus
    from app.routers.cvd_queue import commit_and_dispatch
    from app.routers.cvd_results import result_view
    from app.tasks import app
    from research.tests.check_cvd_claims import fixtures
    from services.shared.db.base import SessionLocal, get_engine
    from services.shared.db.models import AuditLog, Notification
    from services.shared.tenancy import set_session_tenant

    assert app.conf.broker_url == os.environ["CELERY_BROKER_URL"]
    assert app.conf.result_backend == os.environ["CELERY_RESULT_BACKEND"]
    assert app.backend.connparams["host"] == "127.0.0.1"
    assert app.backend.connparams["port"] == make_url(app.conf.broker_url).port
    assert not app.conf.task_always_eager and get_engine().url == app_url
    task = app.tasks[TASK]
    # Only the non-executable, empty profiles from the claim race fixtures.
    with Session(setup) as db, db.begin():
        claim, *_, foreign = fixtures(db)
        run = db.get(CVDRun, claim.run_id)
        run.celery_task_id = None
        tool_id, recipe_id = run.instrument_id, run.cvd_recipe_id

    with SessionLocal() as db:
        set_session_tenant(db, str(claim.org_id))
        assert db.execute(
            text("""
            SELECT current_user, row_security_active('cvd_runs'),
                   row_security_active('cvd_results'), row_security_active('cvd_telemetry')
        """)
        ).one() == ("spectra_app", True, True, True)
        assert db.get(CVDRun, foreign.run_id) is None
        # Exercise the production receipt and routing paths with no explicit queue.
        commit_and_dispatch(db, [claim.run_id], task.delay, org_id=claim.org_id)
        task_id = db.get(CVDRun, claim.run_id).celery_task_id
        assert task_id and client.llen(QUEUE) == 1
        message = json.loads(client.lindex(QUEUE, 0))
        assert message["headers"]["task"] == TASK and message["headers"]["id"] == task_id
        assert message["properties"]["delivery_info"]["routing_key"] == QUEUE

    def persisted():
        with SessionLocal() as db:
            set_session_tenant(db, str(claim.org_id))
            row = db.get(CVDRun, claim.run_id)
            assert row.status == RunStatus.SUCCEEDED and row.celery_task_id == task_id
            assert row.start_time <= row.end_time and row.duration_seconds >= 0
            assert row.custom_metadata["execution_source"] == "simulated"
            result = db.scalars(select(CVDResult)).one()
            view = result_view(result, row)
            assert view["source"] == "simulated"
            assert (view["thickness_nm"], view["uniformity_pct"]) == (12.5, 0.0)
            points = db.scalars(select(CVDTelemetry).order_by(CVDTelemetry.ts)).all()
            assert len(points) == 11
            for i, point in enumerate(points):
                assert point.org_id == claim.org_id and point.cvd_run_id == claim.run_id
                assert point.ts == STAMP + timedelta(seconds=i)
                assert point.temperature_zones_c == {"fixture": i}
                assert point.other_signals["source"] == "simulated"
            notification = db.scalars(select(Notification)).one()
            assert notification.entity_id == str(row.id) and notification.type == "run_completed"
            audit = db.scalars(
                select(AuditLog).where(AuditLog.action == "create:cvd_results")
            ).one()
            assert audit.resource_id == result.id and audit.organization_id == claim.org_id
            return row.start_time, row.end_time, result.id, [p.id for p in points], notification.id

    with fixture_worker(work, app_url.port, claim.run_id, tool_id, recipe_id) as receipt:
        first = receipt(1, task_id)
        assert first == app.AsyncResult(task_id).get(timeout=10)
        assert first["success"] and not first["skipped"] and first["status"] == "succeeded"
        saved = persisted()
        print("Celery discovered and consumed the routed task. Simulated provenance verified.")
        task.apply_async(args=[str(claim.run_id), str(claim.org_id), []], task_id=task_id)
        repeat = receipt(2, task_id)
        assert repeat["success"] and repeat["skipped"] and repeat["status"] == "succeeded"
        denied = task.delay(str(foreign.run_id), str(claim.org_id), [])
        hidden = receipt(3, denied.id)
        assert hidden["skipped"] and hidden["status"] == "not_found"
        assert persisted() == saved
        assert (work / "invocations").read_text().splitlines() == [str(claim.run_id)]
        with SessionLocal() as db:
            set_session_tenant(db, str(foreign.org_id))
            assert db.get(CVDRun, foreign.run_id).status == RunStatus.QUEUED
            assert db.get(CVDRun, claim.run_id) is None
            for model in (CVDResult, CVDTelemetry, Notification):
                assert db.scalar(select(model.id)) is None
        assert client.llen(QUEUE) == 0
        print("Duplicate skipped, foreign record hidden, one result, 11 samples, one notification.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--redis", type=Path, required=True)
    binary = parser.parse_args().redis
    if not __debug__ or not binary.is_absolute() or not os.access(binary, os.X_OK):
        parser.error("Use Python assertions and an absolute local redis-server executable")
    roots = [str(ROOT), str(ROOT / "services/analysis"), str(ROOT / "services/shared")]
    sys.path[:0] = roots
    from research.tests.local_postgres import local_database

    with socket.socket() as pg_socket, socket.socket() as cache_socket:
        pg_socket.bind(("127.0.0.1", 0))
        cache_socket.bind(("127.0.0.1", 0))
        port = pg_socket.getsockname()[1]
        redis_port = cache_socket.getsockname()[1]

    with tempfile.TemporaryDirectory(prefix="cvd-broker-") as tmp:
        work = Path(tmp).resolve()
        _restrict_connections(port, redis_port)
        keys = ("PATH", "LANG", "SPECTRA_TEST_PG_BIN", "LD_LIBRARY_PATH")
        env = {k: os.environ[k] for k in keys if k in os.environ}
        env.update(
            HOME=str(work),
            PYTHONPATH=os.pathsep.join(roots),
            PYTHONDONTWRITEBYTECODE="1",
            OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
            TESTING="true",
            ENVIRONMENT="test",
            SIMULATION_MODE="true",
            OTEL_SDK_DISABLED="true",
            JWT_SECRET=secrets.token_hex(32),
        )
        with patch.dict(os.environ, env, clear=True), local_database(work, port) as postgres:
            owner = make_url(postgres)
            assert (owner.host, owner.port, owner.database, owner.username) == (
                "127.0.0.1",
                port,
                "postgres",
                "spectra_test",
            )
            setup = create_engine(owner, poolclass=NullPool)
            with setup.connect() as conn:
                assert Path(conn.scalar(text("SHOW data_directory"))).resolve() == work / "cluster"
            password = secrets.token_hex(24)
            subprocess.run(
                [sys.executable, "-m", "alembic", "upgrade", "head"],
                cwd=ROOT,
                check=True,
                env=dict(env, ALEMBIC_DATABASE_URL=postgres, SPECTRA_APP_DB_PASSWORD=password),
            )
            app_url = owner.set(username="spectra_app", password=password)
            os.environ["DATABASE_URL"] = app_url.render_as_string(hide_password=False)
            with private_redis(work, binary, redis_port) as client:
                try:
                    verify(work, client, setup, app_url)
                finally:
                    setup.dispose()
    print("CVD isolated broker checks passed.")


if __name__ == "__main__":
    main()
