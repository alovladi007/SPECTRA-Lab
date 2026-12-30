"""Exercise authenticated research endpoints against an immutable release database.

Run as a separate Python process with the repository and services/analysis on
PYTHONPATH. No browser, external login database or running server is required.
"""

import argparse
import json
import os
from pathlib import Path
import secrets
import tempfile
import uuid


def check(
    database,
    browser=None,
    esbuild=None,
    proxy=False,
    parity=False,
    cohort=False,
    sky=False,
    preview=None,
):
    if not database.is_file():
        raise FileNotFoundError(database)
    if preview:
        from research.tests.compare_exports import portable_exports

        # Finish the offline pass before creating any viewer credentials or
        # keeping the service and optional Next.js proxy in memory.
        portable = portable_exports(browser, preview)
    with tempfile.TemporaryDirectory() as work:
        os.environ.update(
            DATABASE_URL="sqlite:///" + work + "/viewer.sqlite",
            TESTING="true",
            JWT_SECRET=secrets.token_hex(32),
            SPECTRA_ALEXANDRIA_DB=str(database.resolve()),
            REDIS_URL="",
        )
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from app.research.router import router
        from research.alexandria import MANIFEST
        from services.shared.auth.jwt import create_token_pair
        from services.shared.db.base import get_engine
        from services.shared.db.models import Organization, User

        manifest = json.loads(MANIFEST.read_bytes())
        engine = get_engine()
        viewer = dict(
            id=str(uuid.uuid4()),
            organization_id=str(uuid.uuid4()),
            name="Test viewer",
            role="viewer",
            email="audit@example.invalid",
        )
        Organization.__table__.create(engine)
        User.__table__.create(engine)
        with engine.begin() as conn:
            conn.execute(
                Organization.__table__.insert().values(
                    id=viewer["organization_id"], name="Test", slug="test"
                )
            )
            conn.execute(User.__table__.insert().values(**viewer, is_active=True))
        tokens = create_token_pair(
            viewer["id"], viewer["organization_id"], viewer["role"], viewer["email"]
        )
        app = FastAPI()
        app.include_router(router)
        root = "/api/v1/research"

        def verify_source(row):
            source = manifest[row["shard"]]
            assert 0 <= row["ordinal"] < source["rows"]
            assert source["file"] == row["file"] and source["sha256"] == row["sha256"]

        try:
            if browser:
                from research.tests.mounted_browser import exercise

                comparison = (portable, viewer, tokens) if preview else None
                exercise(
                    router,
                    tokens["access_token"],
                    work,
                    browser,
                    esbuild,
                    proxy=proxy,
                    comparison=comparison,
                )

            with TestClient(app) as client:
                refresh = {"Authorization": "Bearer " + tokens["refresh_token"]}
                for headers in ({}, refresh):
                    for path in (
                        "/status",
                        "/sky130/0",
                        "/atlas/portable",
                        "/materials/mounts",
                        "/materials/cell/bulk/JVASP-1174",
                        "/atlas/structures",
                        "/atlas/discovery",
                        "/atlas/materials",
                        "/atlas/phase_risk",
                        "/atlas/phase_triage",
                        "/atlas/phase_transfer",
                        "/atlas/phase_calibration",
                        "/atlas/phase_alternatives",
                        "/atlas/families",
                        "/record/agm003195681/family",
                    ):
                        assert client.get(root + path, headers=headers).status_code == 401
                    assert (
                        client.post(root + "/screen", json={}, headers=headers).status_code == 401
                    )
                client.headers.update({"Authorization": "Bearer " + tokens["access_token"]})
                assert client.get(root + "/status").json() == {"full_index": True}
                if os.getenv("SPECTRA_MATERIALS_DIR"):
                    from research.tests.verify_materials_mount import check as check_materials
                    check_materials(client, root)
                if sky:
                    from research.tests.check_sky_parity import check_pairs

                    check_pairs(client, root)
                if cohort:
                    from research.tests.check_screen_cohort import check as check_cohort

                    check_cohort(client, root, database, Path(work))
                if parity:
                    from research.tests.check_screen_parity import check as compare_screens

                    compare_screens(client, root, database, verify_source)
                for key in (
                    "phase_risk",
                    "phase_triage",
                    "phase_transfer",
                    "phase_calibration",
                    "phase_alternatives",
                    "family_study",
                    "overlay_study",
                    "secom_feedback",
                    "screening",
                ):
                    response = client.get(root + "/atlas/" + key)
                    assert response.is_success and response.json()
                seen = set()
                checked = 0
                for offset in (0, 30):
                    page = client.post(root + "/screen", json={"offset": offset, "limit": 30})
                    assert page.is_success, page.text[:200]
                    records = page.json()["rows"]
                    assert len(records) == 30
                    for row in records:
                        assert row["id"] not in seen
                        seen.add(row["id"])
                        verify_source(row)
                    for row in records[::10]:
                        path = root + "/record/" + row["id"]
                        single = client.get(path).json()
                        verify_source(single)
                        family = client.get(path + "/family").json()
                        assert family["composition"] == row["composition"]
                        members = family["rows"]
                        assert sum(r["id"] == row["id"] for r in members) == 1
                        for member in members:
                            verify_source(member)
                            assert member["composition"] == row["composition"]
                            if member["id"] == row["id"]:
                                assert all(v == row[k] == single[k] for k, v in member.items())
                            checked += 1
                print(f"Verified viewer access, {len(seen)} screen rows and {checked} family rows")
        finally:
            engine.dispose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("--browser", type=Path)
    parser.add_argument("--esbuild", type=Path)
    parser.add_argument("--proxy", action="store_true", help="Exercise the Next.js API handlers")
    parser.add_argument(
        "--parity",
        action="store_true",
        help="Check all on-hull records using Node and authenticated pages",
    )
    parser.add_argument(
        "--cohort",
        action="store_true",
        help="Expand and verify a complete local cohort from an authenticated page",
    )
    parser.add_argument(
        "--sky", action="store_true", help="Verify every authenticated SKY130 pair and drain sweep"
    )
    parser.add_argument(
        "--compare-preview",
        type=Path,
        help="Compare all shared downloads with a local Studio build",
    )
    args = parser.parse_args()
    if args.compare_preview and not (args.browser and args.compare_preview.is_file()):
        parser.error("--compare-preview requires a local HTML file, --browser and --esbuild")
    if args.proxy and not args.browser:
        parser.error("--proxy requires --browser and --esbuild")
    if bool(args.browser) != bool(args.esbuild):
        parser.error("Supply --browser and --esbuild together")
    check(
        args.database,
        args.browser,
        args.esbuild,
        args.proxy,
        args.parity,
        args.cohort,
        args.sky,
        args.compare_preview,
    )
