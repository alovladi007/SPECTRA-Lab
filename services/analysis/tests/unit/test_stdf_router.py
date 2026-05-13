"""HTTP-level tests for the STDF upload router.

Strategy mirrors the SCPI instruments-router tests: a throwaway
FastAPI app with only the STDF router mounted + dependency overrides
for auth. The STDF body is synthesized via the writer landed in #28
so the parser + summary path is exercised end-to-end through the
HTTP boundary.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path
from typing import Iterator

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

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
from app.routers.stdf import router as stdf_router  # noqa: E402

from services.shared.db.deps import (  # noqa: E402
    get_current_user,
    require_engineer_or_above,
)
from services.shared.db.models import User, UserRole  # noqa: E402


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_user(role: UserRole = UserRole.ENGINEER) -> User:
    import uuid

    return User(
        id=uuid.uuid4(),
        organization_id=uuid.uuid4(),
        email=f"{role.value}@example.test",
        name=f"Test {role.value}",
        role=role,
        password_hash="x",
        is_active=True,
    )


@pytest.fixture()
def app_with_stdf() -> FastAPI:
    app = FastAPI()
    app.include_router(stdf_router)
    return app


@pytest.fixture()
def client_engineer(app_with_stdf: FastAPI) -> Iterator[TestClient]:
    """TestClient with an engineer user override — passes the auth gate."""
    user = _make_user(UserRole.ENGINEER)
    app_with_stdf.dependency_overrides[get_current_user] = lambda: user
    app_with_stdf.dependency_overrides[require_engineer_or_above] = lambda: user
    with TestClient(app_with_stdf) as client:
        yield client


@pytest.fixture()
def client_viewer(app_with_stdf: FastAPI) -> Iterator[TestClient]:
    """TestClient with a viewer — require_engineer_or_above NOT
    overridden so the real check fires and returns 403."""
    user = _make_user(UserRole.VIEWER)
    app_with_stdf.dependency_overrides[get_current_user] = lambda: user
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
    summary (1 out-of-limits), and wafer map (3 entries)."""
    blob = _build_three_dut_stdf(lot_id="UPLOAD-TEST")
    response = _upload(client_engineer, blob, filename="upload-test.stdf")
    assert response.status_code == 200, response.text
    body = response.json()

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
