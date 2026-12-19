"""Interactive checks for the standalone file and optionally the real Next/FastAPI route.

Run this outside pytest, on an isolated checkout. The live variant creates
a temporary SQLite or PostgreSQL login database and local JWT credentials.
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
from contextlib import contextmanager, ExitStack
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
def live(db, stack=False):
    with tempfile.TemporaryDirectory() as work, ExitStack() as cleanup:
        database = "sqlite:///" + work + "/test.db"
        if stack:
            from local_postgres import local_database

            database = cleanup.enter_context(local_database(work, port()))
        os.environ.update(
            DATABASE_URL=database,
            SIMULATION_MODE="true",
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
        from services.shared.db.models import Organization, User, Notification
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
        Notification.__table__.create(engine)
        with engine.begin() as conn:
            conn.execute(
                Organization.__table__.insert().values(
                    id=user["organization_id"], name="Test", slug="test"
                )
            )
            conn.execute(User.__table__.insert().values(**user, is_active=True))
        engine.dispose()
        if stack:
            for service, variable in (
                ("lims", "LIMS_INTERNAL_URL"),
                ("process_control", "PC_INTERNAL_URL"),
            ):
                n = port()
                os.environ[variable] = f"http://127.0.0.1:{n}"
                cleanup.enter_context(
                    server(
                        [
                            sys.executable,
                            "-m",
                            "uvicorn",
                            "app.main:app",
                            "--app-dir",
                            str(ROOT / "services" / service),
                            "--host",
                            "127.0.0.1",
                            "--port",
                            str(n),
                        ],
                        ROOT,
                        os.environ[variable] + "/health",
                    )
                )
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
    failures = []
    p = browser.new_page(viewport={"width": 1360, "height": 940}, accept_downloads=True)
    p.set_default_timeout(90000 if tokens else 15000)
    p.on("pageerror", lambda e: errors.append(str(e)))
    p.on("crash", lambda _: print("Browser page crashed", flush=True))
    p.on(
        "requestfailed",
        lambda r: (
            print("Request failed", r.url.split("?")[0], r.failure, flush=True)
            if r.resource_type == "script"
            else None
        ),
    )
    if tokens and os.environ.get("PC_INTERNAL_URL"):
        p.on("response", lambda r: failures.append((r.status, r.url)) if r.status >= 500 else None)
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
        if os.environ.get("PC_INTERNAL_URL"):
            for path in (
                "/healthz/lims",
                "/healthz/process-control",
                "/healthz/analysis",
                "/api/v1/lims/notifications?limit=20",
            ):
                check = p.request.get(url.split("/dashboard/")[0] + path, headers=auth)
                assert check.status == 200, (path, check.status)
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
    if tokens:
        try:
            p.locator(".sp-studio").wait_for(timeout=20000)
        except Exception:
            print("Render failed", p.url.split("?")[0], errors, failures, flush=True)
            print("Document state", p.locator("body").inner_text(timeout=2000)[:180], flush=True)
            raise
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
    studio.get_by_role("heading", name="Reported gaps · GaN").wait_for()
    assert "3.400 eV" in studio.inner_text()
    studio.get_by_label("Formula", exact=True).fill("Og")
    assert studio.get_by_role("alert").count() == 1
    studio.get_by_role("button", name="Si", exact=True).click()
    assert len(json.loads(download("Export scores"))["scores"]) == 3
    studio.get_by_role("button", name="Training frequency").click()
    weights = json.loads(download("Export group scores"))
    assert weights["method"] == "empirical" and len(weights["scores"]) == 227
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
    go("Diffraction", "Powder diffraction")
    fit = json.loads(download("Export diffraction fit"))
    assert (
        set(fit["selected"].split(" + ")) == {"AlN", "GaN"} and abs(fit["offsetDeg"] - 0.15) < 1e-7
    )
    upload(download("Export scan CSV"))
    studio.get_by_text("Imported scan", exact=False).first.wait_for()
    assert json.loads(download("Export diffraction fit"))["source"] == "Local scan"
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
    assert not failures, failures
    assert not errors, errors
    p.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("file", type=Path)
    parser.add_argument("--db", type=Path)
    parser.add_argument(
        "--stack",
        action="store_true",
        help="Use temporary PostgreSQL, real LIMS and simulated process-control services",
    )
    parser.add_argument("--browser", type=Path)
    parser.add_argument("--live-only", action="store_true")
    args = parser.parse_args()
    if (args.stack or args.live_only) and not args.db:
        parser.error("--db is required for a live session")

    def browser_run(*params):
        with sync_playwright() as tool:
            browser = tool.chromium.launch(
                executable_path=str(args.browser.resolve()) if args.browser else None
            )
            try:
                exercise(browser, *params)
            finally:
                browser.close()

    if not args.live_only:
        browser_run(args.file.resolve().as_uri())
    if args.db:
        if not shutil.which("node") or not args.db.is_file():
            raise ValueError("Node and extracted database required")
        with live(args.db, args.stack) as params:
            with urllib.request.urlopen(params[0], timeout=90) as r:
                assert r.status == 200
            browser_run(*params)


if __name__ == "__main__":
    main()
