"""Test the FAIR export endpoint (app/api/v1/fair_routes.py).

Exercises the real FAIRDataPackage engine through the HTTP boundary: a posted
dataset descriptor yields a JSON-LD package, DataCite XML, RO-Crate, and a
checksum.
"""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.v1.fair_routes import router


def _client() -> TestClient:
    app = FastAPI()
    app.include_router(router)
    return TestClient(app)


def test_fair_export_produces_real_package():
    r = _client().post(
        "/api/v1/fair/export",
        json={
            "title": "CVD Run 42 dataset",
            "description": "Silicon nitride CVD process data",
            "creators": ["A. Researcher"],
            "process_type": "cvd",
            "lot_id": "LOT-001",
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["dataset_id"]
    assert isinstance(body["json_ld"], dict) and body["json_ld"]
    assert isinstance(body["ro_crate"], dict) and body["ro_crate"]
    assert isinstance(body["datacite_xml"], str) and len(body["datacite_xml"]) > 0
    assert isinstance(body["checksum_sha256"], str) and len(body["checksum_sha256"]) > 0


def test_fair_export_requires_a_creator():
    r = _client().post(
        "/api/v1/fair/export",
        json={"title": "X", "description": "y", "creators": [], "process_type": "cvd"},
    )
    assert r.status_code == 400
