"""Interactive checks for the standalone file and optionally the real Next/FastAPI route.

Run this outside pytest, on an isolated checkout. The live variant creates
only a temporary SQLite file and ephemeral local JWT credentials.
"""

import argparse
import json
import os
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / "apps/web"


def port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@contextmanager
def server(command, cwd, url):
    process = subprocess.Popen(command, cwd=cwd, start_new_session=True)
    try:
        for _ in range(160):
            if process.poll() is not None:
                raise RuntimeError("Server exited")
            try:
                with urllib.request.urlopen(url, timeout=4):
                    break
            except urllib.error.HTTPError:
                break
            except OSError:
                time.sleep(0.5)
        else:
            raise RuntimeError("Startup timed out")
        yield
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()


@contextmanager
def live(db):
    with tempfile.TemporaryDirectory() as work:
        os.environ.update(
            DATABASE_URL="sqlite:///" + work + "/test.db",
            JWT_SECRET=secrets.token_hex(32),
            NEXT_TELEMETRY_DISABLED="1",
            SPECTRA_ALEXANDRIA_DB=str(db.resolve()),
            REDIS_URL="",
            TESTING="true",
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
        )
        from services.shared.auth.jwt import create_token_pair
        from services.shared.db.base import get_engine
        from services.shared.db.models import Organization, User
        import uuid

        user = dict(
            id=str(uuid.uuid4()),
            organization_id=str(uuid.uuid4()),
            name="Test viewer",
            role="viewer",
            email="studio@example.invalid",
        )
        engine = get_engine()
        Organization.__table__.create(engine)
        User.__table__.create(engine)
        with engine.begin() as conn:
            conn.execute(
                Organization.__table__.insert().values(
                    id=user["organization_id"], name="Test", slug="test"
                )
            )
            conn.execute(User.__table__.insert().values(**user, is_active=True))
        engine.dispose()
        api = port()
        base = f"http://127.0.0.1:{api}"
        os.environ["ANALYSIS_INTERNAL_URL"] = base
        with server(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "app.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(api),
            ],
            ROOT,
            base + "/health",
        ):
            web = port()
            url = f"http://127.0.0.1:{web}"
            with server(
                [str(WEB / "node_modules/.bin/next"), "dev", "-H", "127.0.0.1", "-p", str(web)],
                WEB,
                url + "/api/v1/research/status",
            ):
                tokens = create_token_pair(
                    user["id"], user["organization_id"], user["role"], user["email"]
                )
                yield url + "/dashboard/research", user, tokens


def exercise(browser, url, user=None, tokens=None):
    errors = []
    p = browser.new_page(viewport={"width": 1360, "height": 940}, accept_downloads=True)
    p.set_default_timeout(90000 if tokens else 15000)
    p.on("pageerror", lambda e: errors.append(str(e)))
    if tokens:
        root = url.split("/dashboard/")[0] + "/api/v1/research"
        assert p.request.get(root + "/status").status == 401
        assert (
            p.request.get(
                root + "/status", headers={"Authorization": "Bearer " + tokens["refresh_token"]}
            ).status
            == 401
        )
        auth = {"Authorization": "Bearer " + tokens["access_token"]}
        assert p.request.get(root + "/status", headers=auth).json() == {"full_index": True}
        res = p.request.get(root + "/record/agm003195681", headers=auth)
        assert res.ok and len(res.json()["sha256"]) == 64
        p.add_init_script(
            "localStorage.setItem('auth_tokens',"
            + json.dumps(json.dumps(tokens))
            + ");localStorage.setItem('auth_user',"
            + json.dumps(json.dumps(user))
            + ")"
        )
    p.goto(url, wait_until="domcontentloaded")
    studio = p.locator(".sp-studio")

    def go(tab, title):
        studio.get_by_role("button", name=tab, exact=True).click()
        studio.get_by_role("heading", name=title, exact=True).wait_for()
        print("OK", tab, flush=True)

    def download(label):
        with p.expect_download() as download:
            studio.get_by_role("button", name=label, exact=True).click()
        return download.value.path().read_text()

    go("Film design", "Silicon antireflection coatings")
    before = studio.locator(".sp-stat b").first.inner_text()
    studio.get_by_role("slider").first.press("ArrowRight")
    assert len(download("Export spectrum")) > 200
    studio.get_by_role("button", name="Reset").click()
    assert studio.locator(".sp-stat b").first.inner_text() == before
    go("Crystal screen", "Crystal screening")
    assert studio.get_by_text("537 matches", exact=True).count() == 1
    assert len(json.loads(download("Export page"))["rows"]) == 30
    studio.locator("select").first.select_option("1")
    studio.get_by_role("searchbox").fill("GaN")
    studio.get_by_role("button", name="Export page").wait_for()
    if tokens:
        studio.locator("select").first.select_option("2")
        studio.get_by_role("button", name="Search all 5,777,914").click()
        assert len(json.loads(download("Export page"))["rows"]) == 30
        studio.get_by_role("button", name="Next →").click()
        studio.get_by_text("Page 2", exact=True).wait_for()
    go("2D interfaces", "2D interface builder")
    assert "Direct" in download("Export POSCAR")
    go("Yield review", "Yield review simulator")
    assert studio.locator("table tr").count() > 1
    go("Hull audit", "Release sensitivity audit")
    assert "12,104" in studio.inner_text()
    go("Models", "Composition models")
    studio.get_by_label("Formula", exact=True).fill("Og")
    assert studio.get_by_role("alert").count() == 1
    studio.get_by_role("button", name="Si", exact=True).click()
    assert len(json.loads(download("Export scores"))["scores"]) == 3
    go("Hypotheses", "Substitution hypotheses")
    assert "Direct" in download("Export POSCAR")
    assert len(json.loads(download("Export calculation"))["boundary"][0]["grid"]) == 8
    studio.get_by_label("Ionic step", exact=True).press("Home")
    assert "GPAW Gamma step 0" in download("Export POSCAR")
    studio.get_by_label("Cell step").press("ArrowRight")
    assert "GPAW Gamma step 1" in download("Export POSCAR")
    studio.get_by_label("Proposed composition").select_option("1")
    studio.get_by_role("button", name="Parent", exact=True).click()
    assert "Alexandria PBE" in download("Export POSCAR")
    go("Literature", "Research literature")
    studio.get_by_role("button", name="+ Save paper").first.click()
    assert len(json.loads(download("Export reading list (1)"))["records"]) == 1
    go("Overlay", "Wafer overlay")
    example = download("Download simulated CSV")

    def upload(data):
        studio.locator("input[type=file]").set_input_files(
            {"name": "map.csv", "mimeType": "text/csv", "buffer": data.encode()}
        )

    upload("bad")
    studio.get_by_role("alert").wait_for()
    upload(example)
    studio.get_by_text("Imported CSV", exact=False).wait_for()
    result = json.loads(download("Export analysis"))
    assert len(result["analysis"]["selection"]) == 36
    go("Transistors", "Transistor model verification")
    studio.get_by_role("combobox", name="Transistor", exact=True).select_option("4")
    sweep = json.loads(download("Export sweep"))
    assert sweep["rows"][-1][0] == -6
    go("Diodes", "Junction characterization")
    assert ".model SPECTRA_D D(" in download("Export SPICE model")
    assert json.loads(download("Export fit"))["fit"]["n"] == 81
    studio.get_by_label("Bench trace").select_option("sb560_forward")
    upload(download("Export readings"))
    studio.get_by_text("49 of 120 finite points", exact=False).wait_for()
    go("Evidence", "Research evidence")
    studio.get_by_role("searchbox").fill("GMIN")
    studio.get_by_role("button", name="+ Save evidence", exact=True).first.click()
    assert json.loads(download("Export evidence (1)"))["records"][0]["id"] == "gmin"
    studio.get_by_role("button", name="Open Transistors →").first.click()
    studio.get_by_role("heading", name="Transistor model verification").wait_for()
    if not tokens:
        p.set_viewport_size({"width": 390, "height": 844})
        buttons = studio.locator("nav button")
        for i in range(buttons.count()):
            buttons.nth(i).click()
            studio.locator("h2").wait_for()
            assert p.evaluate("document.documentElement.scrollWidth<=innerWidth"), i
    assert not errors, errors
    p.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("file", type=Path)
    parser.add_argument("--db", type=Path)
    parser.add_argument("--browser", type=Path)
    args = parser.parse_args()
    with sync_playwright() as tool:
        browser = tool.chromium.launch(
            executable_path=str(args.browser.resolve()) if args.browser else None
        )
        try:
            exercise(browser, args.file.resolve().as_uri())
            if args.db:
                if not shutil.which("node") or not args.db.is_file():
                    raise ValueError("Node and extracted database required")
                with live(args.db) as params:
                    exercise(browser, *params)
        finally:
            browser.close()


if __name__ == "__main__":
    main()
