"""Test CVD readiness and commit ordering with local records, without a broker or driver."""

from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from app.routers.cvd_queue import check_run_inputs, commit_and_dispatch
from app.schemas.cvd import CVDBatchRunCreate


def request(**overrides):
    values = dict(
        instrument_id=uuid4(),
        cvd_recipe_id=uuid4(),
        process_mode_id=uuid4(),
        lot_id=" A ",
        wafer_ids=["B", "C"],
    )
    return CVDBatchRunCreate(**{**values, **overrides})


@pytest.mark.parametrize(
    "overrides",
    [
        dict(lot_id=" "),
        dict(wafer_ids=["a", " a"]),
        dict(wafer_ids=[" "]),
        dict(wafer_ids=["x" * 101]),
    ],
)
def test_invalid_wafer_batch(overrides):
    with pytest.raises(ValidationError):
        request(**overrides)


def test_check_current_bindings():
    batch = request()
    org = uuid4()
    tool = SimpleNamespace(status="online")
    recipe = SimpleNamespace(
        status="approved", process_mode_id=batch.process_mode_id, film_target="Si"
    )
    mode = SimpleNamespace(energy_mode="thermal", pressure_mode="LPCVD")
    for inputs, code in [
        ([None], 404),
        ([SimpleNamespace(status="offline")], 409),
        ([tool, None], 404),
        ([tool, SimpleNamespace(status="draft")], 409),
        ([tool, SimpleNamespace(status="approved", process_mode_id=uuid4())], 422),
        ([tool, recipe, None], 404),
        ([tool, recipe, batch.process_mode_id, uuid4()], 409),
        ([tool, recipe, mode, None], None),
        ([tool, recipe, SimpleNamespace(energy_mode="laser", pressure_mode="LPCVD"), None], 422),
        ([tool, recipe, SimpleNamespace(energy_mode="plasma", pressure_mode="PECVD"), None], 422),
    ]:
        queries = []

        def scalar(query):
            assert org in query.compile().params.values()
            queries.append(str(query))
            return inputs.pop(0)

        db = SimpleNamespace(scalar=scalar)
        if code is not None:
            with pytest.raises(HTTPException) as exc:
                check_run_inputs(db, batch, org)
            assert exc.value.status_code == code
        else:
            check_run_inputs(db, batch, org)
            assert all("FOR UPDATE" in q for q in queries[:2])
            assert not inputs


def test_failed_commit_prevents_dispatch():
    sent = []

    def fail():
        raise RuntimeError("test transaction failure")

    db = SimpleNamespace(commit=fail, execute=lambda statement: SimpleNamespace(rowcount=1))
    with pytest.raises(RuntimeError, match="transaction failure"):
        commit_and_dispatch(db, [uuid4()], lambda *args: sent.append(args), org_id=uuid4())
    assert not sent


@pytest.mark.parametrize("invalid", [[], [0, 0]])
def test_duplicate_or_absent_records_do_not_publish(invalid):
    with pytest.raises(HTTPException) as exc:
        commit_and_dispatch(None, invalid, None, org_id=uuid4())
    assert exc.value.status_code == 422
