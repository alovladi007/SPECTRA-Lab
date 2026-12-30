"""Read-only SPC history contract against isolated in-memory fixtures."""

from datetime import datetime, timedelta, timezone

import pytest

from services.shared.db.models import SPCSeries, SPCPoint

pytestmark = pytest.mark.integration


def test_spc_history_is_paginated_and_organization_scoped(
    pc_client, shared_auth_header, shared_viewer_token, org1, org2, db_session
):
    def series(org):
        row = SPCSeries(
            organization_id=org.id,
            name="Example",
            path="tests/spc/value",
            metric="value",
            entity_type="run",
        )
        db_session.add(row)
        db_session.flush()
        return row

    mine = series(org1)
    other = series(org2)
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    for i in range(4):
        db_session.add(
            SPCPoint(
                organization_id=org1.id if i < 3 else org2.id,
                series_id=mine.id,
                value=i,
                ts=now + timedelta(days=i),
                violations={"rules": ["Rule 1"]} if i == 2 else (["Rule 2"] if i == 1 else None),
            )
        )
    db_session.commit()
    path = f"/api/v1/spc/series/{mine.id}/points"
    headers = shared_auth_header(shared_viewer_token)
    assert pc_client.get(path).status_code == 401
    first = pc_client.get(path, params={"limit": 2}, headers=headers)
    assert first.status_code == 200, first.text
    assert [r["value"] for r in first.json()] == [2, 1]
    assert first.json()[0]["violations"] == {"rules": ["Rule 1"]}
    assert first.json()[1]["violations"] == {"rules": ["Rule 2"]}
    second = pc_client.get(path, params={"skip": 2, "limit": 2}, headers=headers)
    assert [r["value"] for r in second.json()] == [0]
    assert second.json()[0]["violations"] == {}
    assert (
        pc_client.get(f"/api/v1/spc/series/{other.id}/points", headers=headers).status_code == 404
    )
    assert pc_client.get(path, params={"limit": 0}, headers=headers).status_code == 422
    assert pc_client.get(path, params={"skip": -1}, headers=headers).status_code == 422
