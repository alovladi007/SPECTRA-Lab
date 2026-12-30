"""Simulation state-machine tests. Only SQLite in memory and local test doubles.

Never publish to a queue, start a worker, reach a device or run a deposition model.
"""

import asyncio
from datetime import datetime, timezone
from types import SimpleNamespace
from uuid import uuid4

from fastapi import HTTPException
import pytest
from sqlalchemy import create_engine, event, func, select
from sqlalchemy.orm import sessionmaker

from app.models.cvd import CVDProcessMode, CVDRecipe, CVDResult, CVDRun, CVDTelemetry, RunStatus
from app.routers.cvd_queue import PENDING, commit_and_dispatch
from app.tasks import cvd_tasks as worker
from services.shared.db.base import Base
from services.shared.db.models import AuditLog, Instrument, Organization
from services.shared import notify


@pytest.fixture
def records(monkeypatch):
    engine = create_engine("sqlite://")
    tables = [
        Organization,
        Instrument,
        CVDProcessMode,
        CVDRecipe,
        CVDRun,
        CVDResult,
        CVDTelemetry,
        AuditLog,
    ]
    Base.metadata.create_all(engine, tables=[table.__table__ for table in tables])
    session = sessionmaker(bind=engine, expire_on_commit=False, autoflush=False)
    monkeypatch.setattr(worker, "SessionLocal", session)

    def forbidden(*args, **kwargs):
        pytest.fail("Broker and actual simulators are excluded from these tests")

    monkeypatch.setattr(worker.app, "send_task", forbidden)
    original_constructor = worker._new_simulator
    monkeypatch.setattr(worker, "_new_simulator", forbidden)
    notifications = []
    monkeypatch.setattr(notify, "notify_org", lambda *args, **kwargs: notifications.append(kwargs))
    org_id, instrument, recipe, mode, actor = (uuid4() for _ in range(5))
    with session.begin() as db:
        db.add(Organization(id=org_id, name="Test", slug="test"))
        db.add(
            Instrument(
                id=instrument,
                organization_id=org_id,
                name="Fixture",
                status="online",
                vendor="Test",
                model="Fixture",
                interface="none",
            )
        )
        db.add(
            CVDProcessMode(
                id=mode,
                org_id=org_id,
                name="Test",
                pressure_mode="LPCVD",
                energy_mode="thermal",
                reactor_type="horizontal",
                chemistry_type="standard",
            )
        )
        db.add(
            CVDRecipe(
                id=recipe,
                org_id=org_id,
                name="Test",
                status="approved",
                process_mode_id=mode,
                created_by_id=actor,
                film_target="Si",
                thickness_target_nm=1,
                uniformity_target_pct=1,
                temperature_profile={},
                gas_flows={},
                pressure_setpoints={},
                recipe_steps=[{"step": 1}],
            )
        )

    def make(count=1):
        ids = [uuid4() for _ in range(count)]
        with session.begin() as db:
            for identifier in ids:
                db.add(
                    CVDRun(
                        id=identifier,
                        org_id=org_id,
                        run_number=str(identifier),
                        instrument_id=instrument,
                        operator_id=actor,
                        process_mode_id=mode,
                        cvd_recipe_id=recipe,
                        status=RunStatus.QUEUED,
                        custom_metadata={"lot_id": "TEST"},
                    )
                )
        return ids

    task_id = str(uuid4())

    def dispatch(ids, send=None):
        def accepted(*args):
            return SimpleNamespace(id=task_id)

        with session() as db:
            commit_and_dispatch(db, ids, send or accepted, org_id=org_id)

    def read(identifier):
        with session() as db:
            return db.get(CVDRun, identifier)

    def perform(ids, task=task_id, org=org_id):
        return asyncio.run(worker._execute_batch(ids, org, task))

    yield SimpleNamespace(
        session=session,
        make=make,
        dispatch=dispatch,
        read=read,
        perform=perform,
        org=org_id,
        task=task_id,
        instrument=instrument,
        recipe=recipe,
        mode=mode,
        notifications=notifications,
        new_simulator=original_constructor,
    )
    engine.dispose()


def test_batch_committed_as_one_ordered_message(records):
    ids = records.make(3)
    calls = []

    def send(first, tenant, rest):
        assert all(records.read(x).error_code == PENDING for x in ids)
        calls.append((first, tenant, rest))
        return SimpleNamespace(id=records.task)

    records.dispatch(ids, send)
    assert calls == [(str(ids[0]), str(records.org), [str(x) for x in ids[1:]])]
    assert all(records.read(x).celery_task_id == records.task for x in ids)
    assert all(records.read(x).error_code is None for x in ids)
    with pytest.raises(HTTPException) as exc:
        records.dispatch(ids, send)
    assert exc.value.status_code == 409 and len(calls) == 1


def test_broker_exception_prevents_late_delivery_and_duplicate_publish(records):
    ids = records.make(3)
    calls = []

    def send(*args):
        calls.append(args)
        raise RuntimeError("Receipt unavailable")

    with pytest.raises(HTTPException) as exc:
        records.dispatch(ids, send)
    assert exc.value.status_code == 503 and len(calls) == 1
    assert all(str(x) in exc.value.detail for x in ids)
    assert records.perform(ids)["status"] == "blocked"
    for identifier in ids:
        row = records.read(identifier)
        assert row.status == RunStatus.BLOCKED
        assert row.error_code == "CVD_DELIVERY_UNCONFIRMED"
        assert row.start_time is None


def test_dispatch_failure_cannot_revert_an_early_claim(records):
    ids = records.make()

    def deliver_before_return(first, tenant, rest):
        claimed = worker._claim(ids[0], records.org, records.task)
        assert isinstance(claimed, worker.Simulation)
        raise RuntimeError("No broker response")

    with pytest.raises(HTTPException):
        records.dispatch(ids, deliver_before_return)
    assert records.read(ids[0]).status == RunStatus.RUNNING
    assert records.perform(ids)["skipped"]


def test_wrong_tenant_or_task_cannot_dispatch_or_claim(records):
    ids = records.make()
    with records.session() as db, pytest.raises(HTTPException) as exc:
        commit_and_dispatch(db, ids, None, org_id=uuid4())
    assert exc.value.status_code == 409
    assert records.read(ids[0]).error_code is None
    assert records.perform(ids)["status"] == "unassigned"
    records.dispatch(ids)
    assert records.perform(ids, org=uuid4())["status"] == "not_found"
    assert records.perform(ids, task=str(uuid4()))["status"] == "different_task"
    assert records.read(ids[0]).status == RunStatus.QUEUED


@pytest.mark.parametrize(
    "change", ["offline", "draft", "mode", "film", "empty", "sibling", "result", "started"]
)
def test_worker_rechecks_inputs_and_blocks_the_remainder(records, change):
    ids = records.make(2)
    records.dispatch(ids)
    with records.session.begin() as db:
        recipe = db.get(CVDRecipe, records.recipe)
        if change == "offline":
            db.get(Instrument, records.instrument).status = "maintenance"
        elif change == "draft":
            recipe.status = "draft"
        elif change == "mode":
            db.get(CVDProcessMode, records.mode).org_id = uuid4()
        elif change == "film":
            recipe.film_target = "Unsupported"
        elif change == "empty":
            recipe.film_target = ""
        elif change == "started":
            db.get(CVDRun, ids[0]).start_time = datetime.now(timezone.utc)
        elif change == "sibling":
            db.get(CVDRun, ids[1]).status = RunStatus.PAUSED
        elif change == "result":
            db.add(CVDResult(cvd_run_id=ids[0], org_id=records.org, film_material="Si"))
    outcome = records.perform(ids)
    assert outcome["status"] == "blocked"
    assert records.read(ids[0]).error_code == "CVD_SIMULATION_BLOCKED"
    tail = records.read(ids[1])
    assert tail.status == (RunStatus.PAUSED if change == "sibling" else RunStatus.BLOCKED)
    assert not records.notifications


def test_duplicate_delivery_leaves_live_run_and_queued_sibling_alone(records):
    ids = records.make(2)
    records.dispatch(ids)
    plan = worker._claim(ids[0], records.org, records.task)
    assert isinstance(plan, worker.Simulation)
    original = records.read(ids[0]).start_time
    assert records.perform(ids)["status"] == "running"
    assert records.read(ids[0]).start_time == original
    assert records.read(ids[1]).status == RunStatus.QUEUED
    # Even a concurrent, out-of-order claim must not overlap the running run.
    assert worker._claim(ids[1], records.org, records.task)["status"] == "blocked"
    assert records.read(ids[0]).status == RunStatus.RUNNING


def test_simulations_commit_in_order_preserve_notes_and_skip_replays(records, monkeypatch):
    ids = records.make(3)
    records.dispatch(ids)
    calls = []

    async def simulate(plan):
        assert plan.material == "Si" and plan.energy == "thermal"
        assert all(records.read(x).status == RunStatus.SUCCEEDED for x in calls)
        calls.append(plan.run_id)
        with records.session.begin() as db:
            row = db.get(CVDRun, plan.run_id)
            assert row.status == RunStatus.RUNNING
            row.custom_metadata = {**row.custom_metadata, "notes": "added during simulation"}
        return 0.0, 0.0

    monkeypatch.setattr(worker, "_simulate", simulate)
    monkeypatch.setenv("CVD_ENABLE_POSTPROC", "1")
    monkeypatch.setattr(worker, "predict_virtual_metrology", None)
    outcome = records.perform(ids)
    assert outcome["success"] and calls == ids
    assert len(records.notifications) == len(ids)
    assert all(row["skipped"] for row in records.perform(ids)["outcomes"])
    assert calls == ids and len(records.notifications) == len(ids)
    with records.session() as db:
        for identifier in ids:
            row = db.get(CVDRun, identifier)
            assert row.status == RunStatus.SUCCEEDED and row.duration_seconds is not None
            assert row.custom_metadata["notes"] == "added during simulation"
            assert row.custom_metadata["lot_id"] == "TEST"
            assert row.result.thickness_mean_nm == row.result.thickness_uniformity_pct == 0
            assert row.result.org_id == records.org
            assert row.custom_metadata["result_provenance"] == {
                "source": "simulated",
                "result_id": str(row.result.id),
            }


def test_result_write_failure_rolls_back_before_recording_failure(records, monkeypatch):
    ids = records.make(2)
    records.dispatch(ids)

    async def simulate(plan):
        return 1.0, 2.0

    def reject_insert(mapper, connection, target):
        raise RuntimeError("rejected result insert")

    monkeypatch.setattr(worker, "_simulate", simulate)
    event.listen(CVDResult, "before_insert", reject_insert)
    try:
        with pytest.raises(RuntimeError, match="rejected result insert"):
            records.perform(ids)
    finally:
        event.remove(CVDResult, "before_insert", reject_insert)
    failed = records.read(ids[0])
    assert failed.status == RunStatus.FAILED and failed.end_time
    assert "result_provenance" not in failed.custom_metadata
    assert records.read(ids[1]).status == RunStatus.BLOCKED
    assert not records.notifications
    with records.session() as db:
        assert db.scalar(select(func.count(CVDResult.id))) == 0


def test_ownership_loss_never_overwrites_a_newer_state(records, monkeypatch):
    ids = records.make(2)
    records.dispatch(ids)

    async def interrupted(plan):
        with records.session.begin() as db:
            db.get(CVDRun, plan.run_id).status = RunStatus.ABORTED
        raise RuntimeError("external transition")

    monkeypatch.setattr(worker, "_simulate", interrupted)
    with pytest.raises(RuntimeError, match="external transition"):
        records.perform(ids)
    assert records.read(ids[0]).status == RunStatus.ABORTED
    assert records.read(ids[1]).status == RunStatus.BLOCKED


def test_preclaim_error_is_preserved_without_overwriting_live_claim(records, monkeypatch):
    ids = records.make()
    records.dispatch(ids)

    def fail(*args):
        raise RuntimeError("initial read failed")

    monkeypatch.setattr(worker, "_claim", fail)
    with pytest.raises(RuntimeError, match="initial read failed"):
        records.perform(ids)
    assert records.read(ids[0]).status == RunStatus.BLOCKED


def test_notification_failure_cannot_reverse_a_committed_result(records, monkeypatch):
    ids = records.make()
    records.dispatch(ids)

    async def simulate(plan):
        return 1.0, 2.0

    def unavailable(*args, **kwargs):
        raise RuntimeError("notification error")

    monkeypatch.setattr(worker, "_simulate", simulate)
    monkeypatch.setattr(notify, "notify_org", unavailable)
    assert records.perform(ids)["success"]
    assert records.read(ids[0]).status == RunStatus.SUCCEEDED


def test_fresh_models_by_material_and_mode_no_hardware(records, monkeypatch):
    from app.simulators import lpcvd_thermal, pecvd_plasma

    created = []

    def fake(kind, **settings):
        created.append(kind)
        return SimpleNamespace(simulation_mode=True, hardware=None, **settings)

    monkeypatch.setattr(lpcvd_thermal, "LPCVDThermalSimulator", lambda **kw: fake("thermal", **kw))
    monkeypatch.setattr(pecvd_plasma, "PECVDPlasmaSimulator", lambda **kw: fake("plasma", **kw))
    plan = SimpleNamespace(
        run_id=uuid4(), instrument_id=records.instrument, energy="thermal", material="Si"
    )
    first = records.new_simulator(plan)
    plan.run_id, plan.material = uuid4(), "Si3N4"
    second = records.new_simulator(plan)
    plan.run_id, plan.energy, plan.material = uuid4(), "plasma", "SiO2"
    third = records.new_simulator(plan)
    assert first is not second and second is not third
    assert (first.material, second.material, third.material) == ("Si", "Si3N4", "SiO2")
    assert created == ["thermal", "thermal", "plasma"]
    for hardware, enabled in [(object(), True), (None, False)]:
        monkeypatch.setattr(
            pecvd_plasma,
            "PECVDPlasmaSimulator",
            lambda **kw: SimpleNamespace(simulation_mode=enabled, hardware=hardware),
        )
        with pytest.raises(RuntimeError, match="isolated model"):
            records.new_simulator(plan)


class FakeModel:
    """Only a local callback harness. No device model or broker."""

    async def initialize_hardware(self):
        return True

    async def set_state(self, state):
        return True

    async def execute_recipe(self, recipe, run_id, record):
        for i in range(11):
            await record(
                SimpleNamespace(
                    timestamp=datetime.now(timezone.utc),
                    temperatures={"test": 0.0},
                    pressures={"foreline": 5} if i == 10 else {"chamber": 0.0},
                    gas_flows={},
                    plasma_parameters={"rf_power_w": 0},
                    rotation_speed_rpm=0,
                )
            )
        return True

    def get_film_thickness(self):
        return 0

    def get_uniformity(self):
        return 0


def test_telemetry_flushes_scoped_rows_and_preserves_zeros(records, monkeypatch):
    ids = records.make()
    records.dispatch(ids)
    monkeypatch.setattr(worker, "_new_simulator", lambda plan: FakeModel())
    assert records.perform(ids)["success"]
    with records.session() as db:
        points = db.scalars(select(CVDTelemetry)).all()
        assert len(points) == 11
        assert all(p.org_id == records.org and p.cvd_run_id == ids[0] for p in points)
        assert all(p.other_signals["source"] == "simulated" for p in points)
        assert all(p.rf_power_w == 0 and p.other_signals["rotation_speed_rpm"] == 0 for p in points)
        assert sum(p.chamber_pressure_torr == 0 for p in points) == 10
        assert sum(p.chamber_pressure_torr is None for p in points) == 1


def test_telemetry_failure_prevents_false_success(records, monkeypatch):
    ids = records.make()
    records.dispatch(ids)
    monkeypatch.setattr(worker, "_new_simulator", lambda plan: FakeModel())

    def reject_insert(mapper, connection, target):
        raise RuntimeError("telemetry storage unavailable")

    event.listen(CVDTelemetry, "before_insert", reject_insert)
    try:
        with pytest.raises(RuntimeError, match="telemetry storage unavailable"):
            records.perform(ids)
    finally:
        event.remove(CVDTelemetry, "before_insert", reject_insert)
    assert records.read(ids[0]).status == RunStatus.FAILED
    with records.session() as db:
        assert db.scalar(select(func.count(CVDResult.id))) == 0
        assert db.scalar(select(func.count(CVDTelemetry.id))) == 0


def test_existing_result_and_provenance_survive_a_competing_writer(records, monkeypatch):
    ids = records.make()
    records.dispatch(ids)
    result_id = uuid4()
    provenance = {"source": "submitted", "result_id": str(result_id)}

    async def competing_writer(plan):
        # Emulate a pre-existing writer to exercise the independent worker guard.
        with records.session.begin() as db:
            run = db.get(CVDRun, plan.run_id)
            db.add(
                CVDResult(
                    id=result_id, org_id=plan.org_id, cvd_run_id=plan.run_id, film_material="Si"
                )
            )
            run.custom_metadata = {**run.custom_metadata, "result_provenance": provenance}
        return 1.0, 2.0

    monkeypatch.setattr(worker, "_simulate", competing_writer)
    with pytest.raises(ValueError, match="cannot be overwritten"):
        records.perform(ids)
    assert records.read(ids[0]).custom_metadata["result_provenance"] == provenance
    with records.session() as db:
        assert db.scalars(select(CVDResult.id)).all() == [result_id]


def test_failure_recorded_once_after_cancel(records, monkeypatch):
    ids = records.make(2)
    records.dispatch(ids)

    async def cancelled(plan):
        raise asyncio.CancelledError()

    monkeypatch.setattr(worker, "_simulate", cancelled)
    with pytest.raises(asyncio.CancelledError):
        records.perform(ids)
    first = records.read(ids[0])
    assert first.status == RunStatus.FAILED
    assert records.read(ids[1]).status == RunStatus.BLOCKED
    assert records.perform(ids)["status"] == "failed"
    assert records.read(ids[0]).end_time == first.end_time


def test_committed_state_changes_have_a_tenant_audit_record(records, monkeypatch):
    from services.shared.audit import install_audit_listeners

    ids = records.make()
    records.dispatch(ids)
    install_audit_listeners(records.session)
    monkeypatch.setattr(worker, "_new_simulator", lambda plan: FakeModel())
    assert records.perform(ids)["success"]
    with records.session() as db:
        events = db.scalars(select(AuditLog)).all()
        assert all(event.organization_id == records.org for event in events)
        assert sorted(row.action for row in events) == [
            "create:cvd_results",
            "update:cvd_runs",
            "update:cvd_runs",
        ]


def test_failed_simulation_stops_remaining_wafers(records, monkeypatch):
    ids = records.make(3)
    records.dispatch(ids)

    async def reject_model(plan):
        assert plan.run_id == ids[0]
        return None

    monkeypatch.setattr(worker, "_simulate", reject_model)
    assert records.perform(ids)["status"] == "failed"
    assert records.read(ids[0]).status == RunStatus.FAILED
    assert all(records.read(x).status == RunStatus.BLOCKED for x in ids[1:])
    assert records.notifications[0]["type"] == "run_failed"
    assert len(records.notifications) == 1


def test_unconfirmed_tracking_never_republishes_or_loses_a_confirmed_claim(records, monkeypatch):
    ids = records.make()
    sent = []

    def send(*args):
        sent.append(args)
        return SimpleNamespace(id=records.task)

    def unavailable(db, org):
        raise RuntimeError("Post-commit tracking unavailable")

    monkeypatch.setattr("app.routers.cvd_queue.set_session_tenant", unavailable)
    records.dispatch(ids, send)
    assert len(sent) == 1
    assert records.read(ids[0]).error_code == PENDING
    monkeypatch.setattr(worker, "_new_simulator", lambda plan: FakeModel())
    assert records.perform(ids)["success"]
    assert records.read(ids[0]).celery_task_id == records.task
    assert records.read(ids[0]).error_code is None
