"""Isolated signed-in materials route tests, including a damaged local shard."""

from contextlib import closing
import json
import sqlite3

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from app.research import materials
from app.research.router import router
from services.shared.db.deps import get_current_user


@pytest.fixture
def mounted(tmp_path, monkeypatch):
    from research.materials_lake import populate

    path = tmp_path / "bulk.sqlite"
    rows = [
        dict(
            jid=f"JVASP-{i}",
            formula="Si",
            spg_number=227,
            func="OptB88vdW",
            optb88vdw_bandgap=gap,
            formation_energy_peratom=i * 0.1,
            ehull=i * 0.1,
            atoms=dict(
                cartesian=False,
                elements=["Si"],
                lattice_mat=[[2, 0, 0], [0, 2, 0], [0, 0, 2]],
                coords=[[0, 0, 0]],
            ),
        )
        for i, gap in enumerate([0.0, 1.0, None])
    ]
    with closing(sqlite3.connect(path)) as db:
        summary = populate(db, "bulk", rows)
        summary["records_sha256"] = materials.record_digest(db)
    monkeypatch.setenv("SPECTRA_MATERIALS_DIR", str(tmp_path))
    monkeypatch.delenv("SPECTRA_ALEXANDRIA_DB", raising=False)
    monkeypatch.setattr(materials, "catalog", lambda: {"bulk": summary})
    app = FastAPI()
    app.include_router(router)
    with TestClient(app) as client:
        yield client, path


ROOT = "/api/v1/research/materials"


def test_denied_without_session(mounted):
    client, _ = mounted
    for url in ("/mounts", "/cell/bulk/JVASP-0"):
        assert client.get(ROOT + url).status_code in (401, 403)
    assert client.post(ROOT + "/search", json={"source": "bulk"}).status_code in (401, 403)


def test_filters_paging_and_cells(mounted):
    client, path = mounted
    client.app.dependency_overrides[get_current_user] = lambda: object()
    assert client.get(ROOT + "/mounts").json() == {
        key: ("ready" if key == "bulk" else "absent") for key in materials.KEYS
    }

    def search(**body):
        return client.post(ROOT + "/search", json={"source": "bulk", **body})

    assert search(source="unlisted").status_code == 422
    assert search(source="mp").status_code == 503
    assert search(formula="<Si>").status_code == 422
    assert search(gap_max=True).status_code == 422
    assert search(identifier="../x").status_code == 422
    assert search(element="S").json()["rows"] == []
    assert search(gap_min=0, gap_max=0).json()["rows"][0]["gap"] == 0
    assert len(search(gap_min=0).json()["rows"]) == 2
    first = search(formula="Si2", element="Si", limit=2).json()
    assert first["more"] and len(first["rows"]) == 2
    assert search(formula="Si", limit=2, offset=2).json()["rows"][0]["gap"] is None
    assert len(search(max_hull=0.1, space_group=227).json()["rows"]) == 2
    cell = client.get(ROOT + "/cell/bulk/JVASP-1").json()
    assert cell["cell_digest"] == first["rows"][1]["cell_digest"]
    assert cell["cell"]["species"] == ["Si"]
    assert client.get(ROOT + "/cell/bulk/JVASP-9").status_code == 404
    with closing(sqlite3.connect(path)) as db:
        db.execute("UPDATE geometry SET cell=x'ffff' WHERE ordinal=1")
        db.commit()
    assert client.get(ROOT + "/cell/bulk/JVASP-1").status_code == 503
    with closing(sqlite3.connect(path)) as db:
        db.execute("UPDATE manifest SET data=?", (json.dumps({"source": "mp"}),))
        db.commit()
    assert client.get(ROOT + "/mounts").json()["bulk"] == "invalid"
    assert search(formula="Si").status_code == 503


@pytest.mark.parametrize(
    "query",
    [
        "UPDATE material SET gap=1.1 WHERE ordinal=1",
        "UPDATE material SET formation=0.2 WHERE ordinal=1",
        "UPDATE material SET cell_digest=lower(hex(zeroblob(32))) WHERE ordinal=0",
        "ALTER TABLE geometry RENAME COLUMN cell TO payload",
    ],
)
def test_changed_content_rejected_even_with_expected_counts_and_manifest(mounted, query):
    client, path = mounted
    client.app.dependency_overrides[get_current_user] = lambda: object()
    assert client.get(ROOT + "/mounts").json()["bulk"] == "ready"
    with closing(sqlite3.connect(path)) as db:
        db.execute(query)
        db.commit()
    assert client.get(ROOT + "/mounts").json()["bulk"] == "invalid"
    assert (
        client.post(ROOT + "/search", json={"source": "bulk", "formula": "Si"}).status_code == 503
    )
