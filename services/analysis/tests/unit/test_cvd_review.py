"""CVD recipe review tests use in-memory SQLite with the real role and audit dependencies."""

from types import SimpleNamespace
from uuid import uuid4

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest
from sqlalchemy import create_engine, event, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.models.cvd import CVDProcessMode, CVDRecipe
from app.routers import cvd
from db import deps
from services.shared.audit import install_audit_listeners
from services.shared.db.base import Base
from services.shared.db.models import AuditLog, UserRole


def profile(mode_id):
    return {
        "name": "Review fixture",
        "process_mode_id": str(mode_id),
        "film_target": "Si",
        "thickness_target_nm": 45.25,
        "uniformity_target_pct": 3.2,
        "temperature_profile": {
            "zones": [{"zone": 1, "setpoint_c": 650, "ramp_rate_c_per_min": 10}],
            "soak_time_s": 1,
        },
        "gas_flows": {
            "gases": [{"name": "SiH4", "flow_sccm": 1, "mfc_id": "fixture"}],
            "carrier_gas": "N2",
            "carrier_flow_sccm": 0,
        },
        "pressure_setpoints": {
            "base_pressure_pa": 10,
            "process_pressure_pa": 100,
            "throttle_valve_position_pct": 45,
        },
        "recipe_steps": [{"step": 1, "name": "Fixture", "duration_s": 1, "action": "stabilize"}],
        "tags": ["fixture"],
    }


def decision(revision):
    return dict(
        review_revision=revision,
        rationale="  Checked this simulation fixture.  ",
        confirm_simulation_only=True,
    )


@pytest.fixture
def review(monkeypatch):
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(
        engine, tables=[m.__table__ for m in (CVDProcessMode, CVDRecipe, AuditLog)]
    )
    sessions = sessionmaker(bind=engine, expire_on_commit=False, autoflush=False)
    install_audit_listeners(sessions)
    monkeypatch.setattr(deps, "SessionLocal", sessions)

    def forbidden(*args, **kwargs):
        pytest.fail("A recipe review must never publish a run")

    monkeypatch.setattr(cvd, "commit_and_dispatch", forbidden)
    app = FastAPI()
    app.include_router(cvd.router)
    org, mode = uuid4(), uuid4()

    def actor(role, organization=org):
        return SimpleNamespace(
            id=uuid4(), organization_id=organization, role=role, email="fixture@example.invalid"
        )

    author = actor(UserRole.ENGINEER)
    admin = actor(UserRole.ADMIN)
    pi = actor(UserRole.PI)
    other = actor(UserRole.ADMIN, uuid4())
    with sessions.begin() as db:
        db.add(
            CVDProcessMode(
                id=mode,
                org_id=org,
                name="Fixture mode",
                pressure_mode="LPCVD",
                energy_mode="thermal",
                reactor_type="hot_wall",
                chemistry_type="standard",
            )
        )

    def identify(user):
        if user is None:
            app.dependency_overrides.pop(cvd.get_current_user, None)
        else:
            app.dependency_overrides[cvd.get_current_user] = lambda: user

    with TestClient(app) as client:
        identify(author)
        response = client.post("/api/v1/cvd/recipes", json=profile(mode))
        assert response.status_code == 201, response.text
        recipe = response.json()
        assert recipe["status"] == "draft" and not recipe["approved_by_id"]
        path = "/api/v1/cvd/recipes/" + recipe["id"]
        identify(admin)
        yield SimpleNamespace(
            sessions=sessions,
            mode=mode,
            org=org,
            client=client,
            path=path,
            recipe=recipe,
            author=author,
            admin=admin,
            pi=pi,
            other=other,
            identify=identify,
            actor=actor,
            read=lambda: client.get(path + "/review"),
            approve=lambda data: client.post(path + "/approve", json=data),
        )
    engine.dispose()


@pytest.mark.parametrize("reviewer", ["pi", "admin"])
def test_independent_approval_is_audited_and_immutable(review, reviewer):
    actor = getattr(review, reviewer)
    review.identify(actor)
    before = review.read()
    assert before.status_code == 200
    snapshot = before.json()
    assert snapshot["recipe"] == review.recipe
    assert snapshot["recipe"]["process_mode"]["id"] == str(review.mode)
    assert len(snapshot["review_revision"]) == 64
    assert review.client.get(review.path).json()["status"] == "draft"

    locks = []

    @event.listens_for(review.sessions, "do_orm_execute")
    def track_locks(execution):
        if execution.is_select and "FOR UPDATE" in str(execution.statement):
            locks.append(str(execution.statement))

    data = decision(snapshot["review_revision"])
    response = review.approve(data)
    assert response.status_code == 200, response.text
    assert locks[0].startswith("SELECT cvd_recipes.") and locks[1].startswith(
        "SELECT cvd_process_modes."
    )
    saved = response.json()
    assert saved["status"] == "approved" and saved["is_active"]
    assert saved["approved_by_id"] == str(actor.id)
    assert saved["created_by_id"] == str(review.author.id)
    assert saved["approval_date"]
    assert saved["approval_rationale"] == data["rationale"].strip()
    assert saved["approved_revision"] == data["review_revision"]
    assert "custom_metadata" not in saved
    assert saved["tags"] == ["fixture"]
    assert review.client.get(review.path).json() == saved
    assert review.approve(data).status_code == 409
    assert review.read().status_code == 409
    assert review.client.patch(review.path, json={"description": "edit"}).status_code == 409
    with review.sessions() as db:
        audit = db.scalars(select(AuditLog).where(AuditLog.action == "update:cvd_recipes")).one()
        assert audit.user_id == actor.id and audit.organization_id == review.org
        diff = audit.details["diff"]
        assert diff["status"] == {"before": "draft", "after": "approved"}
        assert diff["approved_by_id"]["after"] == str(actor.id)
        assert diff["approval_date"]["after"]
        decision_log = db.scalars(
            select(AuditLog).where(AuditLog.action == "approve_simulation:cvd_recipes")
        ).one()
        assert decision_log.user_id == actor.id and decision_log.organization_id == review.org
        assert decision_log.resource_id == audit.resource_id
        assert decision_log.details["approved_revision"] == saved["approved_revision"]
        assert decision_log.details["rationale"] == saved["approval_rationale"]
        assert decision_log.details["approval_date"].startswith(saved["approval_date"])


def test_authenticated_role_organization_and_independent_reviewer_required(review):
    data = decision(review.read().json()["review_revision"])
    for user, code in [
        (None, 401),
        (review.actor(UserRole.VIEWER), 403),
        (review.author, 403),
        (review.actor(UserRole.TECHNICIAN), 403),
        (review.other, 404),
    ]:
        review.identify(user)
        assert review.read().status_code == code
        assert review.approve(data).status_code == code
    # Promotion after authoring does not allow self-approval.
    review.author.role = UserRole.PI
    review.identify(review.author)
    assert review.read().status_code == 403
    assert review.approve(data).status_code == 403
    # A reviewer must not edit another author's draft then approve the changes.
    review.identify(review.pi)
    assert review.client.patch(review.path, json={"description": "PI change"}).status_code == 200
    assert review.read().status_code == 403
    assert review.approve(data).status_code == 403
    review.identify(review.admin)
    assert review.read().status_code == 200


def test_confirmation_rationale_and_revision_are_mandatory_and_identity_is_server_owned(review):
    data = decision(review.read().json()["review_revision"])
    for missing in data:
        assert review.approve({k: v for k, v in data.items() if k != missing}).status_code == 422
    for field, value in [
        ("confirm_simulation_only", False),
        ("confirm_simulation_only", 1),
        ("confirm_simulation_only", "true"),
        ("rationale", "  \n  "),
        ("rationale", "\x00"),
        ("rationale", "z" * 2001),
        ("review_revision", "1"),
        ("org_id", str(uuid4())),
        ("approved_by_id", str(uuid4())),
        ("approval_date", "2023-01-01"),
        ("status", "approved"),
        ("custom_metadata", {}),
    ]:
        assert review.approve({**data, field: value}).status_code == 422, field
    review.identify(review.pi)
    assert review.approve(data).status_code == 409  # distinct reviewer
    assert review.client.get(review.path).json() == review.recipe


def test_revalidate_the_locked_draft_even_if_the_user_version_has_not_changed(review):
    snapshot = review.read().json()
    review.identify(review.author)
    updated = review.client.patch(
        review.path,
        json={
            "description": "Latest version",
            "status": "approved",
            "approved_by_id": str(review.admin.id),
            "approval_date": "2024-01-01",
            "custom_metadata": {"simulation_review": {"rationale": "forged"}},
        },
    ).json()
    assert updated["version"] == review.recipe["version"] and updated["status"] == "draft"
    assert not updated["approval_date"] and not updated["approval_rationale"]
    review.identify(review.admin)
    assert review.approve(decision(snapshot["review_revision"])).status_code == 409
    revision = review.read().json()["review_revision"]
    assert revision != snapshot["review_revision"]
    # Simulate a change to nested JSON with the original timestamp and version.
    with review.sessions.begin() as db:
        row = db.scalars(select(CVDRecipe)).one()
        db.execute(
            CVDRecipe.__table__.update().values(
                gas_flows={**row.gas_flows, "carrier_flow_sccm": 10}, updated_at=row.updated_at
            )
        )
    assert review.approve(decision(revision)).status_code == 409
    revision = review.read().json()["review_revision"]
    with review.sessions.begin() as db:
        db.get(CVDProcessMode, review.mode).name = "Changed mode"
    assert review.approve(decision(revision)).status_code == 409
    assert review.client.get(review.path).json()["status"] == "draft"


def test_invalid_or_foreign_mode_cannot_be_reviewed(review):
    with review.sessions.begin() as db:
        db.get(CVDProcessMode, review.mode).org_id = review.other.organization_id
    assert review.read().status_code == 404
    assert review.approve(decision("a" * 64)).status_code == 404


def test_incomplete_profiles_remain_drafts_and_cannot_be_approved(review):
    original = profile(review.mode)
    for field, invalid in [
        ("name", "  "),
        ("version", 0),
        ("film_target", "unsupported"),
        ("temperature_profile", {}),
        ("gas_flows", {"gases": []}),
        ("pressure_setpoints", {}),
        ("pressure_setpoints", {**original["pressure_setpoints"], "process_pressure_pa": True}),
        ("recipe_steps", [{"step": 1}]),
        ("recipe_steps", [{**original["recipe_steps"][0], "target_temperature_c": None}]),
        ("plasma_settings", {"rf_power_w": 1, "frequency_mhz": 1, "bias_voltage_v": None}),
        ("recipe_steps", [{**original["recipe_steps"][0], "duration_s": 0}]),
        ("recipe_steps", [{**original["recipe_steps"][0], "action": "unknown"}]),
        ("recipe_steps", [{**original["recipe_steps"][0], "step": 2}]),
        ("uniformity_target_pct", -1),
        ("thickness_target_nm", -1),
    ]:
        with review.sessions.begin() as db:
            row = db.scalars(select(CVDRecipe)).one()
            old = getattr(row, field)
            setattr(row, field, invalid)
        assert review.read().status_code == 422, field
        with review.sessions.begin() as db:
            row = db.scalars(select(CVDRecipe)).one()
            assert row.status == "draft"
            setattr(row, field, old)
    assert review.read().status_code == 200


def test_plasma_profile_requires_explicit_settings(review):
    with review.sessions.begin() as db:
        row = db.scalars(select(CVDRecipe)).one()
        row.film_target = "SiO2"
        mode = db.get(CVDProcessMode, review.mode)
        mode.energy_mode = "plasma"
        mode.pressure_mode = "PECVD"
    assert review.read().status_code == 422
    with review.sessions.begin() as db:
        db.scalars(select(CVDRecipe)).one().plasma_settings = {"rf_power_w": 1, "frequency_mhz": 1}
    assert review.read().status_code == 200


def test_atomic_failure_rolls_back_both_approval_and_audit(review):
    data = decision(review.read().json()["review_revision"])

    @event.listens_for(review.sessions, "before_commit")
    def fail_commit(session):
        raise RuntimeError("Test commit failure")

    assert review.approve(data).status_code == 500
    assert review.client.get(review.path).json() == review.recipe
    with review.sessions() as db:
        assert (
            db.scalar(
                select(AuditLog.id).where(
                    AuditLog.action.in_(["update:cvd_recipes", "approve_simulation:cvd_recipes"])
                )
            )
            is None
        )


def test_mode_is_locked_then_frozen_only_after_approval(review):
    mode_path = "/api/v1/cvd/process-modes/" + str(review.mode)
    old = review.read().json()["review_revision"]
    review.identify(review.other)
    assert review.client.patch(mode_path, json={"variant": "foreign"}).status_code == 404
    review.identify(review.author)
    assert review.client.patch(mode_path, json={"name": " "}).status_code == 422
    statements = []

    @event.listens_for(review.sessions, "do_orm_execute")
    def observe(execution):
        if execution.is_select:
            statements.append(str(execution.statement))

    update = review.client.patch(mode_path, json={"variant": "updated"})
    assert update.status_code == 200 and update.json()["variant"] == "updated"
    assert "cvd_process_modes" in statements[0] and "FOR UPDATE" in statements[0]
    assert "cvd_recipes.organization_id" in statements[1] and "FOR UPDATE" not in statements[1]
    review.identify(review.admin)
    assert review.approve(decision(old)).status_code == 409
    fresh = review.read().json()
    assert fresh["recipe"]["process_mode"]["variant"] == "updated"
    assert review.approve(decision(fresh["review_revision"])).status_code == 200
    for field, value in [
        ("name", "replacement"),
        ("variant", "changed"),
        ("description", "changed"),
        ("capabilities", {"other": True}),
    ]:
        assert review.client.patch(mode_path, json={field: value}).status_code == 409
    assert review.client.get(mode_path).json() == update.json()


def test_mode_failure_does_not_leak_exception_details(review):
    mode_path = "/api/v1/cvd/process-modes/" + str(review.mode)

    @event.listens_for(review.sessions, "before_commit")
    def interrupted(session):
        raise RuntimeError("Internal database detail")

    result = review.client.patch(mode_path, json={"variant": "changed"})
    assert result.status_code == 500
    assert result.json() == {"detail": "Could not update the process mode"}
    assert review.client.get(mode_path).json()["variant"] is None
