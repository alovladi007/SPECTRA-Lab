"""Use the shared authentication dependency and a real read-only SQLite index."""

import hashlib
import json
import os
import sqlite3

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.methods.optical.ellipsometry import stack_amplitudes
from app.research.router import router
from services.shared.db.deps import get_current_user

os.environ.setdefault("DATABASE_URL", "sqlite://")


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.delenv("SPECTRA_ALEXANDRIA_DB", raising=False)
    app = FastAPI()
    app.include_router(router)
    with TestClient(app) as c:
        yield c


def test_all_research_endpoints_require_auth(client):
    for path in (
        "/status",
        "/atlas/secom_feedback",
        "/atlas/optics",
        "/atlas/sky_guard",
        "/atlas/symmetry",
        "/atlas/family_study",
        "/atlas/families",
        "/record/agm1/family",
        "/atlas/overlay_study",
        "/atlas/film_grid",
        "/atlas/film_process",
        "/atlas/film_confirmation",
        "/atlas/topics",
        "/atlas/title_router",
        "/atlas/screening",
        "/atlas/secom_stability",
        "/sky130/0",
        "/record/agm1",
    ):
        assert client.get("/api/v1/research" + path).status_code in (401, 403)
    assert client.post("/api/v1/research/screen", json={}).status_code in (401, 403)


def test_data_catalog_and_missing_index(client):
    client.app.dependency_overrides[get_current_user] = lambda: object()
    assert client.get("/api/v1/research/status").json() == {"full_index": False}
    assert client.get("/api/v1/research/atlas/unlisted").status_code == 422
    assert client.post("/api/v1/research/screen", json={}).status_code == 503

    def atlas(key):
        r = client.get("/api/v1/research/atlas/" + key)
        assert r.status_code == 200
        return r.json()

    report, model = atlas("topics"), atlas("title_router")
    assert report["publication_sha256"] == model["source_sha256"]
    assert len(report["decisions"]) == len(model["decisions"]) == 720
    assert len(atlas("portable")) == atlas("population")["portable"]
    assert len(atlas("sky_guard")["records"]) == 452
    assert len(atlas("optics")["designs"]) == 20
    assert atlas("families")["offsets"][-1] == 24796
    assert sum(r["records"] for r in atlas("family_study")["all"]) == 5777914
    simulation = atlas("overlay_study")
    assert len(simulation["rows"]) == 648 and simulation["n"] == 4096
    grid = atlas("film_grid")
    assert atlas("film_process")["n"] == 4096
    assert len(atlas("film_confirmation")["cases"]) == 83
    assert len(grid["designs"]) == 20 and all(len(v["rows"]) == 320 for v in grid["designs"])
    assert len(atlas("secom")["folds"]) == 4
    feedback = atlas("secom_feedback")
    assert feedback["fits"] == 213 and len(feedback["profiles"]) == 54
    sensitivity = atlas("secom_stability")
    assert sensitivity["draws"] == 512
    assert sum(map(len, sensitivity["windows"])) == 51
    assert len(atlas("ensemble")["models"]) == 3
    screening = atlas("screening")
    assert len(screening["rows"]) == 2048
    assert len({r["system"] for r in screening["rows"]}) == 1823
    assert all(len(r["scores"]) == 6 for r in screening["rows"])
    assert sum(r["target"] for r in screening["rows"]) == 156
    ranking = atlas("symmetry")
    assert len(ranking["cases"]) == ranking["test"]["informative"]
    assert ranking["identity"]["draws"] == 256
    assert sum(atlas("crystal")[k] for k in ("train", "validation", "test")) == 5777914


def test_screen_units_elements_pagination_and_validation(client, tmp_path, monkeypatch):
    client.app.dependency_overrides[get_current_user] = lambda: object()
    path = tmp_path / "index.sqlite"
    db = sqlite3.connect(path)
    db.executescript(
        """
        CREATE TABLE material(id,formula,composition,system,sg,gap,direct,hull,formation,shard,ordinal);
        INSERT INTO material VALUES('a','Si','Si1','Si',227,1.2,1.2,0.,0,0,0);
        INSERT INTO material VALUES('b','SnS','S1Sn1','S-Sn',10,1.5,1.55,.05,-1,0,1);
        INSERT INTO material VALUES('c','CdS','Cd1S1','Cd-S',20,1.5,1.51,.04,-1,0,2);
        CREATE TABLE source(shard INTEGER PRIMARY KEY,file,sha256,rows);
        INSERT INTO source VALUES(0,'one','aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',6);
    """
    )
    db.close()
    # Exercise row-level checks on a tiny query fixture. A separate test
    # below covers all these routes with real file validation enabled.
    monkeypatch.setattr("app.research.router.database", lambda: path)
    url = "/api/v1/research/screen"
    for body in [{"limit": 201}, {"offset": -1}, {"element": "Sn%"}, {"gap_min": 4}, {"path": "x"}]:
        assert client.post(url, json=body).status_code == 422
    for invalid in [0, 231]:
        assert client.post(url, json={"space_group": invalid}).status_code == 422
    page = client.post(url, json={"element": "S", "space_group": 10}).json()
    assert page["query"]["space_group"] == 10
    assert page["rows"][0]["file"] == "one"
    assert page["rows"][0]["sha256"] == "a" * 64
    assert [row["id"] for row in page["rows"]] == ["b"]
    assert not client.post(url, json={"element": "S", "space_group": 227}).json()["rows"]
    body = {"element": "S", "limit": 1}
    data = client.post(url, json=body).json()
    assert "more" in data and data["more"] and data["rows"][0]["id"] == "c", data
    data = client.post(url, json=dict(body, offset=1)).json()
    assert not data["more"] and data["rows"][0]["id"] == "b"
    assert client.get("/api/v1/research/record/b").json()["sha256"] == "a" * 64
    assert client.get("/api/v1/research/record/no").status_code == 404
    with sqlite3.connect(path) as db:
        db.executemany(
            "INSERT INTO material VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            [
                ("d", "Sn2S2", "S1Sn1", "S-Sn", 10, 0, 0, 0, -1.03, 0, 3),
                ("e", "SnS", "S1Sn1", "S-Sn", 21, 1.6, 1.6, 0, None, 0, 4),
                ("f", "SnS2", "S2Sn1", "S-Sn", 21, 1, 1, 0, -1.1, 0, 5),
            ],
        )
    family = client.get("/api/v1/research/record/b/family").json()
    assert family["composition"] == "S1Sn1"
    assert all(row["file"] == "one" and row["sha256"] == "a" * 64 for row in family["rows"])
    assert [r["id"] for r in family["rows"]] == ["d", "b", "e"]
    assert client.get("/api/v1/research/record/e/family").json() == family
    assert client.get("/api/v1/research/record/no/family").status_code == 404
    assert client.get("/api/v1/research/record/" + "X" * 41 + "/family").status_code == 422


@pytest.mark.parametrize(
    "change",
    [
        "UPDATE source SET sha256='short' WHERE shard=1",
        "UPDATE source SET rows=1 WHERE shard=1",
        "DELETE FROM source WHERE shard=1",
    ],
)
def test_incomplete_family_provenance(client, tmp_path, monkeypatch, change):
    client.app.dependency_overrides[get_current_user] = lambda: object()
    path = tmp_path / "partial.sqlite"
    with sqlite3.connect(path) as db:
        db.executescript("""
            CREATE TABLE material(id,formula,composition,system,sg,gap,direct,hull,formation,shard,ordinal);
            INSERT INTO material VALUES('a','Si','Si1','Si',227,1.2,1.2,0.,0,0,0);
            INSERT INTO material VALUES('b','Si','Si1','Si',227,1.3,1.3,0.,-1,1,1);
            CREATE TABLE source(shard INTEGER PRIMARY KEY,file,sha256,rows);
        """)
        db.executemany(
            "INSERT INTO source VALUES (?,?,?,?)",
            [(0, "a.bz2", "a" * 64, 1), (1, "b.bz2", "b" * 64, 2)],
        )
    # Exercise row-level checks on a tiny query fixture. A separate test
    # below covers all these routes with real file validation enabled.
    monkeypatch.setattr("app.research.router.database", lambda: path)
    root = "/api/v1/research"
    assert [v["file"] for v in client.get(root + "/record/a/family").json()["rows"]] == [
        "b.bz2",
        "a.bz2",
    ]
    with sqlite3.connect(path) as db:
        db.execute(change)
    assert client.get(root + "/record/a").status_code == 200
    assert client.get(root + "/record/b").status_code == 503
    assert client.get(root + "/record/a/family").status_code == 503
    assert client.post(root + "/screen", json={}).status_code == 503


def test_amplitudes_bare_and_quarter_wave():
    lam = np.array([600.0])
    sub = np.array([4 + 0j])
    rs, rp = stack_amplitudes(lam, 0, [], sub)
    assert abs(rs[0]) ** 2 == pytest.approx(0.36)
    assert abs(rp[0]) ** 2 == pytest.approx(0.36)
    rs, rp = stack_amplitudes(lam, 0, [(np.array([2.0]), 75.0)], sub)
    assert max(abs(rs[0]), abs(rp[0])) < 1e-12


def test_allowed_new_artifacts(client):
    client.app.dependency_overrides[get_current_user] = lambda: object()
    for k in ["evidence", "competition", "junction", "gap", "boundary", "electronic", "trajectory"]:
        response = client.get("/api/v1/research/atlas/" + k)
        assert response.status_code == 200
        assert response.json()
        assert "private" in response.headers["cache-control"]


def test_sky_pair_delivery_and_bounds(client):
    client.app.dependency_overrides[get_current_user] = lambda: object()
    sky = client.get("/api/v1/research/atlas/sky").json()
    assert len(sky["pairs"]) == 518
    example = sky["examples"][0]
    for i in [-1, 518]:
        assert client.get(f"/api/v1/research/sky130/{i}").status_code == 404
    assert client.get("/api/v1/research/sky130/nope").status_code == 422
    assert client.get(f"/api/v1/research/sky130/{example['id']}").json() == example
    assert "#VG" in client.get("/api/v1/research/sky130/517").json()["files"][1]


def test_status_rejects_unreadable_or_partial_release(client, tmp_path, monkeypatch):
    client.app.dependency_overrides[get_current_user] = lambda: object()
    path = tmp_path / "index.sqlite"
    monkeypatch.setenv("SPECTRA_ALEXANDRIA_DB", str(path))
    url = "/api/v1/research/status"
    assert client.get(url).status_code == 503
    path.write_bytes(b"invalid index")
    assert client.get(url).status_code == 503
    path.unlink()
    catalog = [[0, "zero.bz2", "a" * 64, 1]]
    with sqlite3.connect(path) as db:
        db.executescript("""
            CREATE TABLE source(shard INTEGER PRIMARY KEY, file, sha256, rows);
            CREATE TABLE material(id,formula,composition,system,sg,gap,direct,hull,formation,shard,ordinal,sites);
        """)
        db.executemany("INSERT INTO source VALUES(?,?,?,?)", catalog)
    assert client.get(url).status_code == 503

    # Model a one-row release to exercise the row count, cache and invalidation.
    monkeypatch.setattr(
        "app.research.router.payload", lambda key: json.dumps({"rows": 1, "shards": 1})
    )
    monkeypatch.setattr(
        "app.research.router.SOURCE_CATALOG",
        hashlib.sha256(json.dumps(catalog, separators=(",", ":")).encode()).hexdigest(),
    )
    assert client.get(url).status_code == 503
    with sqlite3.connect(path) as db:
        db.execute("INSERT INTO material VALUES('a','Si','Si1','Si',227,1.2,1.2,0.,0,0,0,1)")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(
        "app.research.materials.catalog", lambda: {"pbe": {"database_sha256": digest}}
    )
    assert client.get(url).json() == {"full_index": True}
    root = "/api/v1/research"
    assert client.get(root + "/record/a").status_code == 200
    assert client.get(root + "/record/a/family").status_code == 200
    assert client.post(root + "/screen", json={}).status_code == 200
    # Keep the schema, catalog and row count unchanged. A content edit
    # must invalidate every read route, including legacy screens.
    with sqlite3.connect(path) as db:
        db.execute("UPDATE material SET gap=2.3")
    for endpoint in (url, root + "/record/a", root + "/record/a/family"):
        assert client.get(endpoint).status_code == 503
    assert client.post(root + "/screen", json={}).status_code == 503
    with sqlite3.connect(path) as db:
        db.execute("UPDATE source SET sha256=? WHERE shard=0", ("0" * 64,))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert client.get(url).status_code == 503


def test_screen_boolean_bounds(client):
    client.app.dependency_overrides[get_current_user] = lambda: object()
    for key in (
        "gap_min",
        "gap_max",
        "max_hull",
        "direct_margin",
        "space_group",
        "limit",
        "offset",
    ):
        for value in (True, False):
            response = client.post("/api/v1/research/screen", json={key: value})
            assert response.status_code == 422
            assert response.json()["detail"][0]["loc"][-1] == key


@pytest.mark.parametrize(
    ("change", "single_status"),
    [
        ("UPDATE material SET ordinal=0 WHERE id='b'", 200),
        ("UPDATE material SET formation=1e999 WHERE id='b'", 503),
        ("UPDATE material SET formation='unknown' WHERE id='b'", 503),
        ("UPDATE material SET shard=-1 WHERE id='b'", 503),
    ],
)
def test_ambiguous_or_invalid_calculations(client, tmp_path, monkeypatch, change, single_status):
    client.app.dependency_overrides[get_current_user] = lambda: object()
    path = tmp_path / "damaged.sqlite"
    with sqlite3.connect(path) as db:
        db.executescript("""
            CREATE TABLE source(shard INTEGER PRIMARY KEY,file,sha256,rows);
            CREATE TABLE material(id,formula,composition,system,sg,gap,direct,hull,formation,shard,ordinal);
            INSERT INTO material VALUES('a','Si','Si1','Si',227,1.2,1.2,0.,NULL,0,0);
            INSERT INTO material VALUES('b','Si','Si1','Si',227,1.3,1.3,0.,-1,0,1);
        """)
        db.executemany(
            "INSERT INTO source VALUES(?,?,?,?)",
            [(0, "one", "a" * 64, 2), (-1, "bad", "b" * 64, 2)],
        )
    # Exercise row-level checks on a tiny query fixture. A separate test
    # below covers all these routes with real file validation enabled.
    monkeypatch.setattr("app.research.router.database", lambda: path)
    root = "/api/v1/research"
    initial = client.post(root + "/screen", json={})
    assert initial.status_code == 200
    assert initial.json()["rows"][0]["formation"] is None
    with sqlite3.connect(path) as db:
        db.execute(change)
    assert client.get(root + "/record/a").status_code == 200
    assert client.get(root + "/record/b").status_code == single_status
    for response in (client.post(root + "/screen", json={}), client.get(root + "/record/a/family")):
        assert response.status_code == 503
        assert "rows" not in response.json()
