"""HTTP-level tests for the STDF upload router.

Strategy mirrors the SCPI instruments-router tests: a throwaway
FastAPI app with only the STDF router mounted + dependency overrides
for auth + an in-memory SQLite session for the persistence path.
The STDF body is synthesized via the writer landed in #28 so the
parser + summary + persistence path is exercised end-to-end through
the HTTP boundary.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path
from typing import Iterator

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

_ANALYSIS_ROOT = Path(__file__).resolve().parents[2]
if str(_ANALYSIS_ROOT) not in sys.path:
    sys.path.insert(0, str(_ANALYSIS_ROOT))

from app.io.loaders.stdf import (  # noqa: E402
    FAR,
    MIR,
    PIR,
    PRR,
    PTR,
    UnknownRecord,
    write_records,
)
from app.models.stdf import STDFImport, STDFParametricSummary  # noqa: E402
from app.routers.stdf import router as stdf_router  # noqa: E402

from services.shared.db.base import Base  # noqa: E402
from services.shared.db.deps import (  # noqa: E402
    get_current_user,
    get_db,
    require_engineer_or_above,
)
from services.shared.db.models import Organization, User, UserRole  # noqa: E402

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def test_db_session() -> Iterator[Session]:
    """SQLite-in-memory session for the stdf_imports persistence tests.

    Migration 0012 short-circuits on non-Postgres (no RLS), so
    `Base.metadata.create_all` is enough to set up the tables for
    SQLite. Tenant isolation under Postgres RLS is exercised in
    services/shared/tests/test_tenancy.py."""
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    sm = sessionmaker(autocommit=False, autoflush=False, bind=engine, expire_on_commit=False)
    session = sm()
    try:
        yield session
    finally:
        session.close()
        Base.metadata.drop_all(bind=engine)


def _seed_user(session: Session, role: UserRole = UserRole.ENGINEER) -> User:
    """Create an organization + user with the given role in the test DB.
    Needed because stdf_imports.organization_id has an FK to organizations."""
    org = Organization(name=f"Org-{role.value}", slug=f"org-{role.value}")
    session.add(org)
    session.flush()
    user = User(
        organization_id=org.id,
        email=f"{role.value}@example.test",
        name=f"Test {role.value}",
        role=role,
        password_hash="x",
        is_active=True,
    )
    session.add(user)
    session.commit()
    session.refresh(user)
    return user


@pytest.fixture()
def app_with_stdf() -> FastAPI:
    app = FastAPI()
    app.include_router(stdf_router)
    return app


@pytest.fixture()
def client_engineer(
    app_with_stdf: FastAPI,
    test_db_session: Session,
) -> Iterator[TestClient]:
    """TestClient with a DB-backed engineer user override."""
    user = _seed_user(test_db_session, UserRole.ENGINEER)
    app_with_stdf.dependency_overrides[get_current_user] = lambda: user
    app_with_stdf.dependency_overrides[require_engineer_or_above] = lambda: user
    app_with_stdf.dependency_overrides[get_db] = lambda: test_db_session
    with TestClient(app_with_stdf) as client:
        yield client


@pytest.fixture()
def client_viewer(
    app_with_stdf: FastAPI,
    test_db_session: Session,
) -> Iterator[TestClient]:
    """TestClient with a viewer — require_engineer_or_above NOT
    overridden so the real check fires and returns 403."""
    user = _seed_user(test_db_session, UserRole.VIEWER)
    app_with_stdf.dependency_overrides[get_current_user] = lambda: user
    app_with_stdf.dependency_overrides[get_db] = lambda: test_db_session
    with TestClient(app_with_stdf) as client:
        yield client


# ---------------------------------------------------------------------------
# Synthetic STDF builders
# ---------------------------------------------------------------------------


def _mir(lot_id: str = "LOT-1") -> MIR:
    return MIR(
        setup_t=1_700_000_000,
        start_t=1_700_001_000,
        stat_num=1,
        mode_cod="P",
        rtst_cod=" ",
        prot_cod=" ",
        burn_tim=None,
        cmod_cod=" ",
        lot_id=lot_id,
        part_typ="MOSFET-A",
        node_nam="TESTER1",
        tstr_typ="J750",
        job_nam="JOB",
        job_rev="1",
        sblot_id="",
        oper_nam="op",
        exec_typ="",
        exec_ver="",
    )


def _build_three_dut_stdf(lot_id: str = "TEST-LOT") -> bytes:
    """3 dies on a wafer: 2 pass (bin 1), 1 fails (bin 99).
    Single parametric test (Vth) with limits 0.5 to 1.5 V."""
    records = [
        FAR(cpu_type=2, stdf_ver=4),
        _mir(lot_id=lot_id),
        PIR(head_num=1, site_num=1),
        PTR(
            test_num=100,
            head_num=1,
            site_num=1,
            test_flg=0,
            parm_flg=0,
            result=1.0,
            test_txt="VTH",
            alarm_id="",
            units="V",
            lo_limit=0.5,
            hi_limit=1.5,
        ),
        PRR(
            head_num=1,
            site_num=1,
            part_flg=0,
            num_test=1,
            hard_bin=1,
            soft_bin=1,
            x_coord=0,
            y_coord=0,
            test_t=100,
            part_id="D1",
            part_txt="",
            part_fix=b"",
        ),
        PIR(head_num=1, site_num=1),
        PTR(
            test_num=100,
            head_num=1,
            site_num=1,
            test_flg=0,
            parm_flg=0,
            result=1.2,
            test_txt="VTH",
            alarm_id="",
            units="V",
            lo_limit=0.5,
            hi_limit=1.5,
        ),
        PRR(
            head_num=1,
            site_num=1,
            part_flg=0,
            num_test=1,
            hard_bin=1,
            soft_bin=1,
            x_coord=1,
            y_coord=0,
            test_t=100,
            part_id="D2",
            part_txt="",
            part_fix=b"",
        ),
        PIR(head_num=1, site_num=1),
        PTR(
            test_num=100,
            head_num=1,
            site_num=1,
            test_flg=0,
            parm_flg=0,
            result=2.5,  # out of limits
            test_txt="VTH",
            alarm_id="",
            units="V",
            lo_limit=0.5,
            hi_limit=1.5,
        ),
        PRR(
            head_num=1,
            site_num=1,
            part_flg=0x08,  # fail bit
            num_test=1,
            hard_bin=99,
            soft_bin=99,
            x_coord=2,
            y_coord=0,
            test_t=100,
            part_id="D3",
            part_txt="",
            part_fix=b"",
        ),
    ]
    return write_records(records)


def _upload(client: TestClient, blob: bytes, filename: str = "test.stdf"):
    """Helper: POST multipart upload with the given bytes."""
    files = {"file": (filename, io.BytesIO(blob), "application/octet-stream")}
    return client.post("/api/v1/stdf/imports", files=files)


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------


def test_upload_returns_yield_and_parametric_summaries(client_engineer: TestClient):
    """Upload a 3-DUT STDF; verify yield (2/3 pass = 66.67%), parametric
    summary (1 out-of-limits), wafer map (3 entries), and that the
    upload was persisted (import_id present)."""
    blob = _build_three_dut_stdf(lot_id="UPLOAD-TEST")
    response = _upload(client_engineer, blob, filename="upload-test.stdf")
    assert response.status_code == 200, response.text
    body = response.json()

    # Persistence: import_id is the durable handle returned by /imports.
    assert body["import_id"] is not None

    assert body["filename"] == "upload-test.stdf"
    assert body["size_bytes"] == len(blob)
    assert body["parse_duration_ms"] > 0

    ys = body["yield_summary"]
    assert ys["total_dut"] == 3
    assert ys["passed"] == 2
    assert ys["failed"] == 1
    assert ys["yield_pct"] == pytest.approx(2 / 3 * 100, rel=1e-3)
    assert ys["lot_id"] == "UPLOAD-TEST"
    assert ys["bin_counts"] == {"1": 2, "99": 1}

    pss = body["parametric_summaries"]
    assert len(pss) == 1
    ps = pss[0]
    assert ps["test_num"] == 100
    assert ps["test_txt"] == "VTH"
    assert ps["units"] == "V"
    assert ps["count"] == 3
    assert ps["out_of_limits"] == 1
    assert ps["lo_limit"] == pytest.approx(0.5)
    assert ps["hi_limit"] == pytest.approx(1.5)

    wm = body["wafer_map"]
    assert wm is not None
    assert wm["entry_count"] == 3
    assert wm["extent"] == [0, 2, 0, 0]


def test_upload_persists_row_with_parametric_summaries(
    client_engineer: TestClient, test_db_session: Session
):
    """Verify the DB rows actually exist after upload — one stdf_imports
    row + N stdf_parametric_summaries rows (one per test_num)."""
    blob = _build_three_dut_stdf(lot_id="PERSIST-1")
    response = _upload(client_engineer, blob, filename="persist-1.stdf")
    assert response.status_code == 200

    rows = test_db_session.query(STDFImport).all()
    assert len(rows) == 1
    imp = rows[0]
    assert imp.filename == "persist-1.stdf"
    assert imp.lot_id == "PERSIST-1"
    assert imp.total_dut == 3
    assert imp.passed == 2
    assert imp.failed == 1
    assert imp.yield_pct == pytest.approx(2 / 3 * 100, rel=1e-3)
    # bin_counts stored as JSON; SQLite preserves the dict shape but
    # the migration stores hard_bin as a string key (Postgres JSONB
    # quirk). Verify the count, not the exact key type.
    assert sum(imp.bin_counts.values()) == 3

    # Parametric summaries persisted as separate rows.
    psums = (
        test_db_session.query(STDFParametricSummary)
        .filter(STDFParametricSummary.stdf_import_id == imp.id)
        .all()
    )
    assert len(psums) == 1
    psum = psums[0]
    assert psum.test_num == 100
    assert psum.test_txt == "VTH"
    assert psum.count == 3
    assert psum.out_of_limits == 1
    assert psum.organization_id == imp.organization_id  # denormalized for RLS

    # Wafer map serialized as JSON list-of-dicts on the import row.
    assert imp.wafer_map_json is not None
    assert len(imp.wafer_map_json) == 3


def test_upload_returns_warning_for_unknown_records(client_engineer: TestClient):
    """If the STDF contains record types the parser doesn't model (e.g.
    PCR = 1,30), the response surfaces a warning and counts them."""
    records = [
        FAR(cpu_type=2, stdf_ver=4),
        _mir(),
        UnknownRecord(rec_typ=1, rec_sub=30, data=b"\x00\x01"),  # PCR
        UnknownRecord(rec_typ=1, rec_sub=40, data=b"\x00\x01"),  # HBR
    ]
    blob = write_records(records)
    response = _upload(client_engineer, blob)
    assert response.status_code == 200
    body = response.json()
    assert body["unknown_record_count"] == 2
    assert len(body["warnings"]) >= 1
    assert "ignored 2 record(s)" in body["warnings"][0]


def test_upload_no_prrs_warns_empty_yield(client_engineer: TestClient):
    """A file with FAR + MIR but no PRRs has empty yield — must surface
    a warning, not silently return total_dut=0 with no explanation."""
    blob = write_records([FAR(cpu_type=2, stdf_ver=4), _mir()])
    response = _upload(client_engineer, blob)
    assert response.status_code == 200
    body = response.json()
    assert body["yield_summary"]["total_dut"] == 0
    assert any("no Part Results Records" in w for w in body["warnings"])


# ---------------------------------------------------------------------------
# Error paths
# ---------------------------------------------------------------------------


def test_upload_rejects_empty_file(client_engineer: TestClient):
    """Empty body → 400. Empty file is a UI mistake, not a parser issue."""
    response = _upload(client_engineer, b"")
    assert response.status_code == 400
    assert "empty" in response.json()["detail"]


def test_upload_rejects_garbage_bytes(client_engineer: TestClient):
    """Random bytes that aren't a valid STDF → 400 with the parser's
    explanation in the body."""
    garbage = b"this is not an stdf file" * 10
    response = _upload(client_engineer, garbage)
    assert response.status_code == 400
    assert "invalid STDF" in response.json()["detail"]


def test_upload_rejects_missing_far(client_engineer: TestClient):
    """A file whose first record isn't FAR → 400."""
    import struct

    # Just a fake "MIR header" with zero data — first record isn't FAR.
    fake = struct.pack("<H", 0) + bytes([1, 10])
    response = _upload(client_engineer, fake)
    assert response.status_code == 400
    assert "invalid STDF" in response.json()["detail"]


def test_upload_rejects_viewer_with_403(client_viewer: TestClient):
    """RBAC: viewer must be 403'd by require_engineer_or_above
    before the parser runs."""
    blob = _build_three_dut_stdf()
    response = _upload(client_viewer, blob)
    assert response.status_code == 403


# ---------------------------------------------------------------------------
# Cpk / NaN / Inf coercion — JSON can't encode non-finite floats
# ---------------------------------------------------------------------------


def test_upload_coerces_non_finite_cpk_to_none(client_engineer: TestClient):
    """All-identical parametric results yield std=0 → Cpk=inf in the
    dataclass. The router coerces non-finite floats to None on the wire
    so JSON serialization works."""
    # 5 DUTs, all with result=1.0 → std=0 → Cpk=inf
    records: list = [FAR(cpu_type=2, stdf_ver=4), _mir()]
    for i in range(5):
        records.extend(
            [
                PIR(head_num=1, site_num=1),
                PTR(
                    test_num=200,
                    head_num=1,
                    site_num=1,
                    test_flg=0,
                    parm_flg=0,
                    result=1.0,
                    test_txt="X",
                    alarm_id="",
                    units="V",
                    lo_limit=0.5,
                    hi_limit=1.5,
                ),
                PRR(
                    head_num=1,
                    site_num=1,
                    part_flg=0,
                    num_test=1,
                    hard_bin=1,
                    soft_bin=1,
                    x_coord=i,
                    y_coord=0,
                    test_t=10,
                    part_id=f"D{i}",
                    part_txt="",
                    part_fix=b"",
                ),
            ]
        )
    blob = write_records(records)
    response = _upload(client_engineer, blob)
    assert response.status_code == 200
    pss = response.json()["parametric_summaries"]
    assert len(pss) == 1
    # std=0, so Cpk is inf in the dataclass → None on the wire.
    assert pss[0]["std"] == 0.0
    assert pss[0]["cpk"] is None


def test_upload_no_wafer_when_no_xy_coords(client_engineer: TestClient):
    """Packaged-part test: PRRs without X/Y coords. wafer_map should
    be null on the response, not an empty object."""
    records: list = [FAR(cpu_type=2, stdf_ver=4), _mir()]
    for i in range(3):
        records.extend(
            [
                PIR(head_num=1, site_num=1),
                PRR(
                    head_num=1,
                    site_num=1,
                    part_flg=0,
                    num_test=0,
                    hard_bin=1,
                    soft_bin=1,
                    x_coord=None,
                    y_coord=None,
                    test_t=0,
                    part_id=f"P{i}",
                    part_txt="",
                    part_fix=b"",
                ),
            ]
        )
    blob = write_records(records)
    response = _upload(client_engineer, blob)
    assert response.status_code == 200
    assert response.json()["wafer_map"] is None


# ---------------------------------------------------------------------------
# GET /imports — list view
# ---------------------------------------------------------------------------


def test_list_imports_empty(client_engineer: TestClient):
    """No uploads yet → empty list with zero total."""
    response = client_engineer.get("/api/v1/stdf/imports")
    assert response.status_code == 200
    body = response.json()
    assert body["items"] == []
    assert body["total"] == 0
    assert body["limit"] == 50
    assert body["offset"] == 0


def test_list_imports_returns_recent_first(client_engineer: TestClient, test_db_session: Session):
    """Upload 3 files; list returns them most-recent-first.

    SQLite's CURRENT_TIMESTAMP has second-level resolution (not
    sub-millisecond), so rapid-fire uploads in the same test can tie
    on created_at and break a chronological-order assertion. We post
    one upload via the endpoint (to exercise the persistence path)
    and then seed the other two directly through the DB session with
    explicit, distinct timestamps. The list endpoint's ordering
    behavior is what we want to verify, not the timestamp clock."""
    from datetime import datetime, timedelta, timezone

    # One real upload to exercise the POST → persistence path.
    blob = _build_three_dut_stdf(lot_id="LIST-LOT-0")
    resp = _upload(client_engineer, blob, filename="file-0.stdf")
    assert resp.status_code == 200
    real_import = test_db_session.query(STDFImport).first()
    # Stamp the real upload with an explicit timestamp so we control ordering.
    base = datetime(2026, 5, 14, 12, 0, 0, tzinfo=timezone.utc)
    real_import.created_at = base
    test_db_session.commit()

    # Seed two more rows with later timestamps so the order is
    # deterministic regardless of clock resolution.
    for i in (1, 2):
        imp = STDFImport(
            organization_id=real_import.organization_id,
            user_id=real_import.user_id,
            filename=f"file-{i}.stdf",
            size_bytes=100,
            parse_duration_ms=1.0,
            lot_id=f"LIST-LOT-{i}",
            total_dut=0,
            passed=0,
            failed=0,
            yield_pct=0.0,
            bin_counts={},
            unknown_record_count=0,
            warnings=[],
            created_at=base + timedelta(seconds=i),
        )
        test_db_session.add(imp)
    test_db_session.commit()

    response = client_engineer.get("/api/v1/stdf/imports")
    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 3
    assert len(body["items"]) == 3
    # Order is created_at DESC — most recent first.
    filenames = [item["filename"] for item in body["items"]]
    assert filenames == ["file-2.stdf", "file-1.stdf", "file-0.stdf"]
    # Each item has the summary fields, not the parametric/wafer detail.
    for item in body["items"]:
        assert "id" in item
        assert "yield_pct" in item
        assert "lot_id" in item
        assert "parametric_summaries" not in item  # list view excludes detail


def test_list_imports_filter_by_lot_id(client_engineer: TestClient):
    """The `lot_id` query param filters the list to a specific lot."""
    for lot in ("LOT-A", "LOT-A", "LOT-B"):
        blob = _build_three_dut_stdf(lot_id=lot)
        _upload(client_engineer, blob, filename=f"{lot}.stdf")

    response = client_engineer.get("/api/v1/stdf/imports?lot_id=LOT-A")
    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 2
    assert all(item["lot_id"] == "LOT-A" for item in body["items"])


def test_list_imports_pagination(client_engineer: TestClient, test_db_session: Session):
    """`limit` + `offset` round-trip cleanly. 5 rows seeded with
    distinct timestamps so the order is deterministic regardless
    of the SQLite clock granularity."""
    from datetime import datetime, timedelta, timezone

    # Seed one row via the real upload path (to ensure org/user are set up),
    # then four more directly with explicit timestamps.
    blob = _build_three_dut_stdf(lot_id="P-0")
    resp = _upload(client_engineer, blob, filename="page-0.stdf")
    assert resp.status_code == 200
    first = test_db_session.query(STDFImport).first()
    base = datetime(2026, 5, 14, 12, 0, 0, tzinfo=timezone.utc)
    first.created_at = base
    test_db_session.commit()

    for i in range(1, 5):
        imp = STDFImport(
            organization_id=first.organization_id,
            user_id=first.user_id,
            filename=f"page-{i}.stdf",
            size_bytes=100,
            parse_duration_ms=1.0,
            lot_id=f"P-{i}",
            total_dut=0,
            passed=0,
            failed=0,
            yield_pct=0.0,
            bin_counts={},
            unknown_record_count=0,
            warnings=[],
            created_at=base + timedelta(seconds=i),
        )
        test_db_session.add(imp)
    test_db_session.commit()

    response = client_engineer.get("/api/v1/stdf/imports?limit=2&offset=2")
    assert response.status_code == 200
    body = response.json()
    assert body["limit"] == 2
    assert body["offset"] == 2
    assert body["total"] == 5
    assert len(body["items"]) == 2
    # Reverse chronological: most-recent at offset 0, so offset 2 +
    # offset 3 are page-2.stdf and page-1.stdf.
    assert [it["filename"] for it in body["items"]] == ["page-2.stdf", "page-1.stdf"]


def test_list_imports_rejects_bad_pagination(client_engineer: TestClient):
    """Pydantic boundary validation rejects limit > 500 and negative offset."""
    response = client_engineer.get("/api/v1/stdf/imports?limit=1000")
    assert response.status_code == 422
    response = client_engineer.get("/api/v1/stdf/imports?offset=-1")
    assert response.status_code == 422


# ---------------------------------------------------------------------------
# GET /imports/{id} — detail view
# ---------------------------------------------------------------------------


def test_get_import_returns_full_payload(client_engineer: TestClient):
    """POST → GET round-trip on the same id returns the full shape:
    yield summary + parametric summaries + wafer map + warnings."""
    blob = _build_three_dut_stdf(lot_id="ROUND-TRIP")
    post_resp = _upload(client_engineer, blob, filename="rt.stdf")
    import_id = post_resp.json()["import_id"]
    assert import_id is not None

    response = client_engineer.get(f"/api/v1/stdf/imports/{import_id}")
    assert response.status_code == 200
    body = response.json()

    assert body["id"] == import_id
    assert body["filename"] == "rt.stdf"
    ys = body["yield_summary"]
    assert ys["lot_id"] == "ROUND-TRIP"
    assert ys["total_dut"] == 3
    assert ys["yield_pct"] == pytest.approx(2 / 3 * 100, rel=1e-3)

    assert len(body["parametric_summaries"]) == 1
    assert body["parametric_summaries"][0]["test_num"] == 100

    wm = body["wafer_map"]
    assert wm is not None
    assert wm["entry_count"] == 3


def test_get_import_returns_404_for_unknown_id(client_engineer: TestClient):
    """Unknown import_id (or one not visible to this org under RLS in
    Postgres) → 404 — not 500."""
    import uuid

    response = client_engineer.get(f"/api/v1/stdf/imports/{uuid.uuid4()}")
    assert response.status_code == 404


def test_get_import_rejects_malformed_uuid(client_engineer: TestClient):
    """A non-UUID path param → 422 from FastAPI's path-validation layer."""
    response = client_engineer.get("/api/v1/stdf/imports/not-a-uuid")
    assert response.status_code == 422


# ---------------------------------------------------------------------------
# GET /trends/yield — yield trend over time
# ---------------------------------------------------------------------------


def _seed_imports_with_yields(
    session: Session,
    org_id,
    user_id,
    *,
    yields: list,
    part_typ: str = "MOSFET-A",
    base_dt=None,
) -> list:
    """Seed N STDFImport rows with the given yield_pct values and
    distinct, ordered created_at timestamps. Returns the inserted rows.

    Used by trend tests so the time-ordering is deterministic
    regardless of clock granularity."""
    from datetime import datetime, timedelta, timezone

    if base_dt is None:
        base_dt = datetime(2026, 5, 14, 12, 0, 0, tzinfo=timezone.utc)
    out = []
    for i, y in enumerate(yields):
        imp = STDFImport(
            organization_id=org_id,
            user_id=user_id,
            filename=f"lot-{i}.stdf",
            size_bytes=100,
            parse_duration_ms=1.0,
            lot_id=f"LOT-{i}",
            part_typ=part_typ,
            tstr_typ="J750",
            total_dut=100,
            passed=int(y),
            failed=100 - int(y),
            yield_pct=float(y),
            bin_counts={},
            unknown_record_count=0,
            warnings=[],
            created_at=base_dt + timedelta(hours=i),
        )
        session.add(imp)
        out.append(imp)
    session.commit()
    return out


def test_yield_trend_returns_chronological_series(
    client_engineer: TestClient, test_db_session: Session
):
    """Yield trend returns one point per import, ordered created_at ASC.
    Verifies the headline-dashboard chart shape."""
    user = test_db_session.query(User).first()
    _seed_imports_with_yields(
        test_db_session, user.organization_id, user.id, yields=[80, 85, 90, 75, 95]
    )

    response = client_engineer.get("/api/v1/stdf/trends/yield")
    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 5
    # Chronological ASC by created_at → matches insertion order.
    assert [p["yield_pct"] for p in body["series"]] == [80.0, 85.0, 90.0, 75.0, 95.0]
    assert [p["lot_id"] for p in body["series"]] == [
        "LOT-0",
        "LOT-1",
        "LOT-2",
        "LOT-3",
        "LOT-4",
    ]


def test_yield_trend_filter_by_part_typ(client_engineer: TestClient, test_db_session: Session):
    """part_typ filter narrows the series to one product."""
    user = test_db_session.query(User).first()
    _seed_imports_with_yields(
        test_db_session,
        user.organization_id,
        user.id,
        yields=[80, 90],
        part_typ="MOSFET-A",
    )
    _seed_imports_with_yields(
        test_db_session,
        user.organization_id,
        user.id,
        yields=[60, 70],
        part_typ="MOSFET-B",
    )

    response = client_engineer.get("/api/v1/stdf/trends/yield?part_typ=MOSFET-B")
    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 2
    assert all(p["part_typ"] == "MOSFET-B" for p in body["series"])
    assert [p["yield_pct"] for p in body["series"]] == [60.0, 70.0]


def test_yield_trend_time_window(client_engineer: TestClient, test_db_session: Session):
    """`since` / `until` filters narrow the time range. 5 imports over
    5 hours; pick the middle 3."""
    from datetime import datetime, timezone

    user = test_db_session.query(User).first()
    base = datetime(2026, 5, 14, 12, 0, 0, tzinfo=timezone.utc)
    _seed_imports_with_yields(
        test_db_session,
        user.organization_id,
        user.id,
        yields=[10, 20, 30, 40, 50],
        base_dt=base,
    )

    # Pass via params= so httpx URL-encodes the `+` in the timezone
    # offset. Building the URL by hand and embedding the raw "+" lets
    # the URL decoder turn it into a space and Pydantic 422s.
    response = client_engineer.get(
        "/api/v1/stdf/trends/yield",
        params={
            "since": "2026-05-14T13:00:00+00:00",  # hour 1
            "until": "2026-05-14T15:00:00+00:00",  # hour 3
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["count"] == 3
    assert [p["yield_pct"] for p in body["series"]] == [20.0, 30.0, 40.0]


def test_yield_trend_empty_returns_empty_series(client_engineer: TestClient):
    """No matching imports → empty series, count=0."""
    response = client_engineer.get("/api/v1/stdf/trends/yield")
    assert response.status_code == 200
    body = response.json()
    assert body["series"] == []
    assert body["count"] == 0


def test_yield_trend_limit_caps_results(client_engineer: TestClient, test_db_session: Session):
    """limit clamps the number of returned points."""
    user = test_db_session.query(User).first()
    _seed_imports_with_yields(
        test_db_session, user.organization_id, user.id, yields=list(range(10))
    )

    response = client_engineer.get("/api/v1/stdf/trends/yield?limit=3")
    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 3


def test_yield_trend_rejects_bad_limit(client_engineer: TestClient):
    """Pydantic boundary validation: limit > 1000 → 422."""
    response = client_engineer.get("/api/v1/stdf/trends/yield?limit=10000")
    assert response.status_code == 422


# ---------------------------------------------------------------------------
# GET /trends/parametric/{test_num} — Cpk drift over time
# ---------------------------------------------------------------------------


def _seed_parametric_trend(
    session: Session,
    org_id,
    user_id,
    *,
    cpk_series: list,
    test_num: int = 100,
    test_txt: str = "VTH",
    units: str = "V",
) -> list:
    """Seed N imports + parametric summaries with the given Cpk values
    and ordered timestamps. Returns the parent imports."""
    from datetime import datetime, timedelta, timezone

    base = datetime(2026, 5, 14, 12, 0, 0, tzinfo=timezone.utc)
    imports = []
    for i, cpk in enumerate(cpk_series):
        imp = STDFImport(
            organization_id=org_id,
            user_id=user_id,
            filename=f"trend-{i}.stdf",
            size_bytes=100,
            parse_duration_ms=1.0,
            lot_id=f"LOT-{i}",
            part_typ="MOSFET-A",
            total_dut=100,
            passed=95,
            failed=5,
            yield_pct=95.0,
            bin_counts={},
            unknown_record_count=0,
            warnings=[],
            created_at=base + timedelta(hours=i),
        )
        session.add(imp)
        session.flush()  # need imp.id
        imp.parametric_summaries.append(
            STDFParametricSummary(
                organization_id=org_id,
                test_num=test_num,
                test_txt=test_txt,
                units=units,
                count=100,
                invalid=0,
                mean=1.0,
                std=0.1,
                min=0.7,
                max=1.3,
                p1=0.75,
                p50=1.0,
                p99=1.25,
                lo_limit=0.5,
                hi_limit=1.5,
                cpk=cpk,
                out_of_limits=0,
            )
        )
        imports.append(imp)
    session.commit()
    return imports


def test_parametric_trend_returns_chronological_cpk_series(
    client_engineer: TestClient, test_db_session: Session
):
    """Cpk-drift trend: one point per import for the given test_num,
    chronological ASC by import.created_at."""
    user = test_db_session.query(User).first()
    _seed_parametric_trend(
        test_db_session,
        user.organization_id,
        user.id,
        cpk_series=[1.67, 1.50, 1.40, 1.33, 1.20],
        test_num=100,
    )

    response = client_engineer.get("/api/v1/stdf/trends/parametric/100")
    assert response.status_code == 200
    body = response.json()
    assert body["test_num"] == 100
    assert body["test_txt"] == "VTH"
    assert body["units"] == "V"
    assert body["count"] == 5
    # Cpk drifting downward across the 5 imports.
    assert [p["cpk"] for p in body["series"]] == [1.67, 1.50, 1.40, 1.33, 1.20]
    # Each point includes the import-level facets useful for grouping in the UI.
    assert [p["lot_id"] for p in body["series"]] == [
        "LOT-0",
        "LOT-1",
        "LOT-2",
        "LOT-3",
        "LOT-4",
    ]


def test_parametric_trend_filter_by_part_typ(client_engineer: TestClient, test_db_session: Session):
    """part_typ filter on the JOIN narrows to one product."""
    user = test_db_session.query(User).first()
    # Two imports under MOSFET-A.
    _seed_parametric_trend(test_db_session, user.organization_id, user.id, cpk_series=[1.5, 1.4])
    # One under MOSFET-B (re-using the seed helper but tweaking part_typ
    # is awkward; insert directly for the variant).
    from datetime import datetime, timezone

    imp = STDFImport(
        organization_id=user.organization_id,
        user_id=user.id,
        filename="b.stdf",
        size_bytes=100,
        parse_duration_ms=1.0,
        lot_id="LOT-B",
        part_typ="MOSFET-B",
        total_dut=100,
        passed=50,
        failed=50,
        yield_pct=50.0,
        bin_counts={},
        unknown_record_count=0,
        warnings=[],
        created_at=datetime(2026, 5, 14, 20, 0, 0, tzinfo=timezone.utc),
    )
    test_db_session.add(imp)
    test_db_session.flush()
    imp.parametric_summaries.append(
        STDFParametricSummary(
            organization_id=user.organization_id,
            test_num=100,
            test_txt="VTH",
            units="V",
            count=100,
            invalid=0,
            mean=1.0,
            std=0.1,
            min=0.7,
            max=1.3,
            p1=0.75,
            p50=1.0,
            p99=1.25,
            lo_limit=0.5,
            hi_limit=1.5,
            cpk=0.9,
            out_of_limits=10,
        )
    )
    test_db_session.commit()

    response = client_engineer.get("/api/v1/stdf/trends/parametric/100?part_typ=MOSFET-B")
    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 1
    assert body["series"][0]["part_typ"] == "MOSFET-B"
    assert body["series"][0]["cpk"] == pytest.approx(0.9)


def test_parametric_trend_unknown_test_num_returns_empty(
    client_engineer: TestClient, test_db_session: Session
):
    """A test_num that doesn't exist in any import → empty series, not 404.
    Trends naturally return empty when there's no data; 404 would conflate
    'no data yet' with 'invalid test_num'."""
    user = test_db_session.query(User).first()
    _seed_parametric_trend(
        test_db_session, user.organization_id, user.id, cpk_series=[1.5], test_num=100
    )

    response = client_engineer.get("/api/v1/stdf/trends/parametric/9999")
    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 0
    assert body["series"] == []
    # test_txt + units are empty when no data — the chart axis can fall
    # back to displaying the test_num directly.
    assert body["test_txt"] == ""
    assert body["units"] == ""


def test_parametric_trend_rejects_non_int_test_num(client_engineer: TestClient):
    """`test_num` is a path int — FastAPI 422s on non-int."""
    response = client_engineer.get("/api/v1/stdf/trends/parametric/not-a-number")
    assert response.status_code == 422
