"""Interactive checks for the standalone file and optionally the real Next/FastAPI route.

Run this outside pytest, on an isolated checkout. The live variant creates
a temporary SQLite or PostgreSQL login database and local JWT credentials.
"""

import argparse
from hashlib import sha256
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
if not __package__:
    # Support the documented direct invocation as well as python -m.
    sys.path.insert(0, str(ROOT))


def port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@contextmanager
def server(command, cwd, url, env=None):
    process = subprocess.Popen(command, cwd=cwd, start_new_session=True, env=env)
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


def packaged_web(work):
    build = WEB / ".next"
    if not (build / "standalone/server.js").is_file():
        raise FileNotFoundError("Build apps/web with npm run build first")
    directory = work / "web"
    shutil.copytree(build / "standalone", directory, symlinks=True)
    shutil.copytree(build / "static", directory / ".next/static", dirs_exist_ok=True)
    shutil.copytree(WEB / "public", directory / "public", dirs_exist_ok=True)
    return directory


@contextmanager
def live(db, stack=False, standalone=False):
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
            # Assemble in a temporary folder so production-mode tests never
            # mutate a developer's build. Match apps/web/Dockerfile exactly.
            if standalone:
                directory = packaged_web(Path(work))
                command = ["node", "server.js"]
                environment = dict(os.environ, HOSTNAME="127.0.0.1", PORT=str(web))
            else:
                directory = WEB
                command = [
                    str(WEB / "node_modules/.bin/next"),
                    "dev",
                    "-H",
                    "127.0.0.1",
                    "-p",
                    str(web),
                ]
                environment = None
            with server(command, directory, url + "/api/v1/research/status", environment):
                tokens = create_token_pair(
                    user["id"], user["organization_id"], user["role"], user["email"]
                )
                yield url + "/dashboard/research", user, tokens


def check_study_tables(page, studio):
    """Check both scrolling directions and text legibility after a resize."""
    from playwright.sync_api import expect

    page.set_viewport_size({"width": 320, "height": 790})
    for tab, tables in [
        ("Film design", ["Deposition sensitivity", "Coating confirmation", "Ranked film designs"]),
        (
            "Crystal screen",
            ["Composition statistics", "Structure calculations", "Ranked composition records"],
        ),
        ("Overlay", ["Simulated wafer results", "Largest error replay"]),
        ("Models", ["Screening records"]),
        ("Yield review", ["Inspection methods", "Daily inspection queue"]),
    ]:
        studio.get_by_role("button", name=tab, exact=True).click()
        if tab == "Film design":
            studio.get_by_role("button", name="Tolerance search", exact=True).click()
            studio.get_by_role("button", name="Load a ranking disagreement").click()
        elif tab == "Crystal screen":
            studio.get_by_text("Compare structures for ", exact=False).first.click()
            box = studio.get_by_role("checkbox", name="Show only rows inside the energy window")
            expect(box).to_be_visible()
            size = box.bounding_box()
            assert size and 16 <= size["width"] <= 26
            box.check()
            box.uncheck()
        elif tab == "Yield review":
            studio.get_by_role("button", name="Refit stability", exact=True).click()
        for name in tables:
            area = studio.get_by_role("region", name=name, exact=True)
            right = studio.get_by_role("button", name="Next columns in " + name, exact=True)
            left = studio.get_by_role("button", name="Previous columns in " + name, exact=True)
            expect(area).to_be_visible()
            expect(right).to_be_enabled()
            expect(left).to_be_disabled()
            expect(right).to_have_attribute("aria-controls", area.get_attribute("id"))
            expect(area).to_have_attribute("tabindex", "0")
            right.press("Enter")
            expect(left).to_be_enabled()
            assert area.evaluate("box => box.scrollLeft") > 0
            left.press("Space")
            expect(left).to_be_disabled()
            assert area.evaluate("box => box.scrollLeft") <= 1
        if tab in ("Crystal screen", "Overlay", "Models"):
            svg = studio.locator("svg.sp-study-plot").first
            expect(svg).to_be_visible()
            expect(svg).to_have_attribute("role", "img")
            fits = svg.evaluate(
                """svg => {
                    const bounds = svg.getBoundingClientRect()
                    const labels = Array.from(svg.querySelectorAll('text'), e => e.getBoundingClientRect())
                    return labels.length > 5 && labels.every((b, i) =>
                        b.height >= 10 && b.left >= bounds.left - 1 && b.right <= bounds.right + 1 &&
                        !labels.slice(0, i).some(a => a.left < b.right && b.left < a.right &&
                            a.top < b.bottom && b.top < a.bottom))
                }"""
            )
            assert fits, tab
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        print("OK narrow tables", tab, flush=True)
    page.set_viewport_size({"width": 1360, "height": 940})
    expect(
        studio.get_by_role("button", name="Next columns in Daily inspection queue")
    ).to_have_count(0)


def check_screening(studio, download):
    """Change both rankings and carry a parenthesized source formula to the ensemble."""

    def export():
        return json.loads(download("Export screening comparison"))

    result = export()
    assert result["budget"] == 204 and len(result["list"]) == 2048
    assert result["first"]["hits"] == 94 and result["second"]["hits"] == 106
    assert result["first"]["group"] == 8 and result["overlap"] == 141
    assert len(result["view"]["matchingIds"]) == 126
    studio.get_by_role("button", name="Next records", exact=True).click()
    studio.get_by_role("combobox", name="Ranking A", exact=True).select_option("3")
    studio.get_by_role("combobox", name="Ranking B", exact=True).select_option("4")
    studio.get_by_role("button", name="Swap rankings", exact=True).click()
    medium = export()
    assert medium["first"]["hits"] == 102 and medium["second"]["hits"] == 87
    studio.get_by_role("slider", name="Screening budget").press("End")
    all_rows = export()
    assert all_rows["overlap"] == 2048 and all_rows["sharedHits"] == 156
    assert all_rows["view"]["matchingIds"] == []
    row = next(r for r in result["list"] if "(" in r["formula"])
    studio.get_by_role("combobox", name="Show records", exact=True).select_option("All")
    studio.get_by_role("searchbox", name="Find a material").fill(row["id"])
    studio.get_by_role("button", name="Load screening record " + row["id"]).click()
    assert studio.get_by_label("Formula", exact=True).input_value() == row["composition"]
    assert studio.get_by_label("Space group", exact=True).input_value() == str(row["sg"])
    studio.get_by_role("button", name="GaN", exact=True).click()


def exercise(browser, url, user=None, tokens=None, *, capture=None, reports=None):
    errors = []
    failures = []
    p = browser.new_page(viewport={"width": 1360, "height": 940}, accept_downloads=True)
    p.set_default_timeout(90000 if tokens or capture is not None else 15000)
    if capture is not None:
        # The comparison only uses a verified local preview and our loopback app.
        prefix = url.split("/dashboard/")[0] + "/" if tokens else None
        p.route(
            "**/*",
            lambda route: (
                route.continue_()
                if route.request.url == url or (prefix and route.request.url.startswith(prefix))
                else route.abort()
            ),
        )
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
        family_url = root + "/record/agm003195681/family"
        assert p.request.get(family_url).status == 401
        group = p.request.get(family_url, headers=auth)
        assert group.ok and group.json()["composition"] == res.json()["composition"]
        members = group.json()["rows"]
        assert sum(row["id"] == "agm003195681" for row in members) == 1
        assert all(row["composition"] == group.json()["composition"] for row in members)

        p.add_init_script(
            "if (location.origin === "
            + json.dumps(url.split("/dashboard/")[0])
            + ") {"
            + "localStorage.setItem('auth_tokens',"
            + json.dumps(json.dumps(tokens))
            + ");localStorage.setItem('auth_user',"
            + json.dumps(json.dumps(user))
            + ")}"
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
        if capture is not None and tokens and tab in ("2D interfaces", "Overlay", "SKY130"):
            # Independent studies do not share input state. Unload the earlier
            # atlas data before the next group, and exercise session restore.
            p.reload(wait_until="domcontentloaded")
            studio.wait_for()
        studio.get_by_role("button", name=tab, exact=True).click()
        studio.get_by_role("heading", name=title, exact=True).wait_for()
        print("OK", tab, flush=True)

    def download(label, *, shared=True):
        # Give Chromium time to finish the preceding download and React time to repaint.
        p.wait_for_timeout(500)
        timeout = 90000 if capture is not None else 30000
        with p.expect_download(timeout=timeout) as download:
            studio.get_by_role("button", name=label, exact=True).click(timeout=timeout)
        raw = download.value.path().read_bytes()
        if reports is not None and shared:
            reports.append((download.value.suggested_filename, raw))
        if capture is not None and shared:
            capture.append(
                (label, download.value.suggested_filename, len(raw), sha256(raw).hexdigest())
            )
        return raw.decode("utf-8")

    go("Film design", "Silicon antireflection coatings")
    before = studio.locator(".sp-stat b").first.inner_text()
    studio.get_by_role("slider").first.press("ArrowRight")
    assert len(download("Export spectrum")) > 200
    studio.get_by_role("button", name="Reset").click()
    assert studio.locator(".sp-stat b").first.inner_text() == before
    go("Tolerance search", "Coating tolerance search")
    studio.get_by_role("combobox", name="Angle range").select_option("60")
    studio.get_by_role("combobox", name="Nominal stack limit").select_option("150")
    studio.get_by_role("combobox", name="Deposition tolerance").select_option("7")
    studio.get_by_role("combobox", name="Band mean limit").select_option("5")
    grid = json.loads(download("Export coating search"))
    assert grid["processSensitivity"]["threshold"] == 0.10
    assert len(grid["processSensitivity"]["scenarios"]) == 3
    choice = grid["selected"]
    assert len(grid["ranking"]) == 20 and sum(choice["nm"]) <= 150
    assert abs(grid["replay"] - choice["worst"]) < 1e-9
    studio.get_by_role("button", name="Load nominal films").click()
    assert float(studio.get_by_role("slider", name="Top film").input_value()) == choice["nm"][0]
    assert float(studio.get_by_role("slider", name="Lower film").input_value()) == choice["nm"][1]
    assert studio.get_by_role("slider", name="Thickness tolerance").input_value() == "7"
    studio.get_by_role("button", name="Load a ranking disagreement").click()
    selected = json.loads(download("Export coating search"))
    assert selected["order"] == "share" and selected["confirmation"]["gain"] > 0
    assert selected["ranking"][0]["design"] == selected["confirmation"]["target"]["design"]
    studio.get_by_label("Rank film pairs by").select_option("peak")
    reference = json.loads(download("Export coating search"))
    assert reference["selected"]["design"] == selected["confirmation"]["base"]["design"]
    go("Crystal screen", "Crystal screening")
    assert studio.get_by_text("537 matches", exact=True).count() == 1

    def compare_table(screen, *, mounted=False):
        from research.replay_screen import check_table

        csv_text = download("Page CSV" if mounted else "All matches CSV", shared=not mounted)
        with tempfile.TemporaryDirectory() as temp:
            data_path = Path(temp) / "screen.csv"
            data_path.write_bytes(csv_text.encode("utf-8"))
            check_table(screen, data_path)

    initial = json.loads(download("Export page"))
    assert len(initial["rows"]) == 30
    cohort = json.loads(download("Export all matches"))
    compare_table(cohort)
    assert cohort["scope"] == "cohort" and cohort["page"] is None
    assert len(cohort["rows"]) == cohort["audit"]["matches"] == 537
    assert cohort["rows"][:30] == initial["rows"] and initial["more"]
    assert sum(s["excluded"] for s in cohort["audit"]["stages"]) == 4646 - 537
    details = studio.get_by_text("How sensitive is this screen to the cutoffs?", exact=True)
    details.click()
    studio.get_by_role("button", name="Compare one-step changes").click()
    study = json.loads(download("Export sensitivity"))
    saved_study = dict(study)
    assert study.pop("sensitivity")["always"] == dict(calculations=494, compositions=484)
    assert study == cohort
    assert json.loads(download("Export page")) == initial
    details.click()
    group = initial["rows"][0]["sg"]
    space_group = studio.get_by_role("combobox", name="Space group number", exact=True)
    space_group.select_option(str(group))
    assert not studio.get_by_role("button", name="Export sensitivity", include_hidden=True).count()
    subset = json.loads(download("Export page"))
    assert subset["filters"]["space_group"] == group and subset["rows"]
    assert all(row["sg"] == group for row in subset["rows"])
    reopen = studio.get_by_text("Reopen and verify a saved screen", exact=True)
    reopen.click()

    def open_screen(saved, status):
        studio.get_by_label("Open saved screen", exact=True).set_input_files(
            {
                "name": "screen.json",
                "mimeType": "application/json",
                "buffer": json.dumps(saved).encode(),
            }
        )
        studio.get_by_text(status, exact=False).wait_for()

    open_screen(saved_study, "cutoff comparison verified")
    assert space_group.input_value() == "0"
    details.click()
    assert json.loads(download("Export sensitivity")) == saved_study
    details.click()
    open_screen(dict(initial, rows=initial["rows"][::-1]), "Current screen retained.")
    assert json.loads(download("Export page")) == initial
    reopen.click()
    studio.get_by_text("Compare structures for ", exact=False).first.click()
    family = json.loads(download("Export structure comparison"))
    assert family["result"]["window"] == 50 and any(
        member["id"] == family["reference"] for member in family["result"]["records"]
    )
    studio.get_by_label("Formation energy window").first.select_option("100")
    assert json.loads(download("Export structure comparison"))["result"]["window"] == 100
    coverage = json.loads(download("Export composition study"))
    assert coverage["all"]["records"] == 5777914
    assert coverage["linked"]["compositions"] == 4123 and coverage["energy"] == 100
    assert coverage["linked"]["series"][4]["changed"] == 956
    series = next(row for row in coverage["linked"]["series"] if row["window"] == 100)
    assert len(coverage["examples"]) == series["changed"]
    studio.get_by_role("combobox", name="Ranked composition").select_option(index=1)
    different = json.loads(download("Export composition study"))
    assert different["selectedComposition"] == coverage["examples"][1]["key"]
    assert different["selectedRecords"] != coverage["selectedRecords"]
    cohorts = coverage["cohortComparison"]
    assert cohorts["denominator"] == "compared"
    combined = cohorts["linked"]["n"] + cohorts["unlinked"]["n"]
    assert combined == next(r["compared"] for r in coverage["all"]["series"] if r["window"] == 100)
    positive = studio.get_by_role("checkbox", name="Require at least one gap")
    positive.check()
    restricted = json.loads(download("Export composition study"))["cohortComparison"]
    assert restricted["denominator"] == "positive"
    assert restricted["linked"]["n"] == series["positive"]
    positive.uncheck()
    same = studio.get_by_role("checkbox", name="Compare gaps within the same space group")
    same.check()
    grouped = json.loads(download("Export composition study"))
    assert grouped["cohortComparison"]["outcome"] == "withinGroup"
    assert grouped["exampleScope"] == "within-space-group"
    assert len(grouped["examples"]) == series["sameGroup"]
    chosen = next(v for v in grouped["examples"] if v["key"] == grouped["selectedComposition"])
    by_id = {r["id"]: r for r in grouped["selectedRecords"]}
    assert by_id[chosen["lowId"]]["sg"] == by_id[chosen["highId"]]["sg"] == chosen["group"]
    same.uncheck()
    studio.get_by_label("Minimum gap spread").select_option("1")
    studio.get_by_label("Elements in composition").select_option(label="2")
    pair = json.loads(download("Export composition study"))
    assert pair["all"]["elements"] == "2" and pair["linked"]["spread"] == 1
    studio.get_by_role("combobox", name="Collection", exact=True).select_option("1")
    portable = json.loads(download("Export page"))
    assert portable["filters"]["max_hull"] == 0
    assert portable["filters"]["space_group"] is None
    assert portable["audit"]["matches"] == 22435
    studio.get_by_role("searchbox").fill("missing-record-xyz")
    empty = json.loads(download("Export all matches"))
    compare_table(empty)
    assert empty["rows"] == [] and empty["audit"]["compositions"] == 0
    reopen.click()
    open_screen(portable, "Verified 30 saved records in On-hull index")
    assert json.loads(download("Export page")) == portable
    open_screen(empty, "Verified 0 saved records in On-hull index")
    assert studio.get_by_role("searchbox").input_value() == "missing-record-xyz"
    reopen.click()
    studio.get_by_role("searchbox").fill("GaN")
    studio.get_by_role("button", name="Export page").wait_for()
    if tokens:
        studio.get_by_role("combobox", name="Collection", exact=True).select_option("2")
        studio.get_by_role("button", name="Search all 5,777,914").click()
        full = json.loads(download("Export page", shared=False))
        compare_table(full, mounted=True)
        assert len(full["rows"]) == 30
        assert "manifest" not in full and "audit" not in full
        assert full["scope"] == "page" and full["limit"] == 30 and full["offset"] == 0
        assert not studio.get_by_role("button", name="Export all matches").count()
        assert all(r["file"] and len(r["sha256"]) == 64 for r in full["rows"])
        local = studio.get_by_text("Reproduce all matches locally", exact=True)
        local.click()
        studio.get_by_text("python -m research.screen_cohort", exact=False).wait_for()
        local.click()
        studio.get_by_text("Compare structures for ", exact=False).first.click()
        load = studio.get_by_role("button", name="Load alternatives from full index")
        export = studio.get_by_role("button", name="Export structure comparison")
        load.or_(export).first.wait_for()
        if load.is_visible():
            load.click()
        compared = json.loads(download("Export structure comparison", shared=False))
        assert compared["reference"] == full["rows"][0]["id"]
        assert compared["collection"] == "Mounted Alexandria index"
        selected = next(
            r for r in compared["result"]["records"] if r["id"] == compared["reference"]
        )
        assert selected["sha256"] == full["rows"][0]["sha256"]
        assert compared["composition"] == full["rows"][0]["composition"]
        studio.get_by_role("button", name="Next →").click()
        studio.get_by_text("Page 2", exact=True).wait_for()
        next_page = json.loads(download("Export page", shared=False))
        studio.get_by_role("combobox", name="Collection", exact=True).select_option("0")
        reopen.click()
        open_screen(next_page, "Verified 30 saved records in Full PBE database · page 2")
        assert json.loads(download("Export page", shared=False)) == next_page
    go("2D interfaces", "2D interface builder")
    assert "Direct" in download("Export POSCAR")
    go("Yield review", "Yield review simulator")
    assert studio.locator("table tr").count() > 1
    daily = json.loads(download("Export daily inspection"))
    assert daily["current"]["reviewed"] == 111 and daily["current"]["hits"] == 6
    assert daily["zeroDelay"]["hits"] == 12
    assert sum(w["delta"] for w in daily["windows"]) == -6
    sweep = daily["capacitySweep"]["steps"]
    assert len(sweep) == 100 and [s["capacity"] for s in sweep if s["delta"] < 0] == [
        13,
        23,
        32,
        74,
        86,
    ]
    studio.get_by_role("combobox", name="Explore a decline", exact=True).select_option("13")
    studio.get_by_role("button", name="827 · 2008-09-13", exact=True).click()
    shifted = json.loads(download("Export daily inspection"))
    assert shifted["selectedDate"] == "2008-09-13" and shifted["current"]["reviewed"] == 143
    assert shifted["current"]["capacity"] == 13 and shifted["current"]["hits"] == 6
    studio.get_by_role("region", name="Inspection capacity sensitivity").get_by_role(
        "button", name="10%", exact=True
    ).click()
    last = daily["windows"][-1]
    area = studio.get_by_role("region", name="Reporting lag by test window")
    area.get_by_role("button").last.click()
    assert json.loads(download("Export daily inspection"))["selectedDate"] == last["start"]
    studio.get_by_role("combobox", name="Refit frequency", exact=True).select_option("week")
    studio.get_by_role("combobox", name="Inspection date", exact=True).select_option("20")
    assert json.loads(download("Export daily inspection"))["current"]["hits"] == 9
    assert daily["overlap"] <= 111
    assert len(daily["gained"]) - len(daily["lost"]) == -6
    studio.get_by_role("combobox", name="History before cutoff", exact=True).select_option("14")
    studio.get_by_role("combobox", name="Reporting lag", exact=True).select_option("3")
    replay = json.loads(download("Export daily inspection"))
    assert replay["current"]["span"] == 14 and replay["current"]["delay"] == 3
    assert replay["current"]["reviewed"] == 111
    go("Refit stability", "Refit stability across dates")
    studio.get_by_role("combobox", name="Forward window").select_option("3")
    studio.locator(".sp-days button").last.click()
    daily = json.loads(download("Export refit stability"))
    assert daily["selectedDate"] == daily["days"][-1]["date"]
    assert len(daily["days"]) == 51 and daily["reviews"] == 111
    studio.get_by_role("slider", name="Share inspected").press("End")
    all_rows = json.loads(download("Export refit stability"))
    assert all_rows["found"] == all_rows["failures"] == 46
    assert all_rows["reviews"] == 1117 and all_rows["expectedOverlap"] == 1
    go("Hull audit", "Release sensitivity audit")
    assert "12,104" in studio.inner_text()
    go("Models", "Composition models")
    studio.get_by_role("heading", name="Reported gaps · GaN").wait_for()
    assert "3.400 eV" in studio.inner_text()
    check_screening(studio, download)
    go("Held-out cases", "Compare space groups")
    studio.get_by_role("combobox", name="Comparison outcome").select_option("mixed")
    sampled = json.loads(download("Export symmetry ranking"))
    assert any(0 < r["observed"]["pass"] < r["observed"]["rows"] for r in sampled["candidates"])
    studio.get_by_role("button", name="Load comparison into virtual candidate").click()
    assert studio.get_by_label("Formula", exact=True).input_value() == sampled["formula"]
    assert sum(r["votes"] for r in sampled["candidates"]) == 256
    studio.get_by_label("Formula", exact=True).fill("Og")
    assert studio.get_by_role("alert").count() == 1
    studio.get_by_role("button", name="Si", exact=True).click()
    assert len(json.loads(download("Export scores"))["scores"]) == 3
    studio.get_by_role("button", name="Training frequency").click()
    weights = json.loads(download("Export group scores"))
    assert weights["method"] == "empirical" and len(weights["scores"]) == 227
    studio.get_by_role("button", name="Hide a value").click()
    studio.get_by_role("button", name="Answer unknown").click()
    assert "Correct. A required value was withheld." in studio.inner_text()
    cases = json.loads(download("Export three questions"))["cases"]
    assert len(cases) == 3 and all(set(v) == {"prompt", "source"} for v in cases)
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
    go("Review predictions", "Title routing · 12 research areas")
    studio.get_by_label("Review decisions").select_option("wrong")
    cases = json.loads(download("Export title decisions"))
    assert len(cases["rows"]) == 111 and cases["filters"]["status"] == "wrong"
    studio.get_by_role("button", name="Analyze full title").first.click()
    assert studio.get_by_label("Paper title").input_value() == cases["rows"][0]["title"]
    studio.get_by_label("Paper title").fill("SiC MOSFET")
    studio.get_by_role("button", name="Hide search vocabulary").click()
    studio.get_by_text("No matching features.", exact=False).wait_for()
    studio.get_by_role("button", name="Full title", exact=True).click()
    title = json.loads(download("Export title analysis"))
    assert title["result"]["ranked"][0]["field"] == "Power devices"
    studio.locator(".sp-budget").first.click()
    assert (
        studio.locator("label:not(.sp-jump)")
        .get_by_role("combobox", name="Research area", exact=True)
        .input_value()
        == "Power devices"
    )
    assert studio.get_by_role("button", name="Export reading list (1)").count() == 1
    go("Overlay", "Wafer overlay")
    studio.get_by_label("Comparison metric").select_option("p95")
    studio.get_by_label("Error target (nm)").fill("0.5")
    target = json.loads(download("Export simulation study"))["budgetScreen"]
    assert [r["first"] for r in target["results"]] == [60, 48, 60]
    studio.get_by_role("button", name="Space filling sustained budget, 48 marks").click()
    assert studio.get_by_label("Study budget").input_value() == "48"
    studio.get_by_label("Require all simulated fields").check()
    assert json.loads(download("Export simulation study"))["budgetScreen"]["fields"] == [0, 1, 2, 3]
    example = download("Download simulated CSV")

    def upload(data, label="Open CSV"):
        studio.get_by_label(label, exact=True).set_input_files(
            {"name": "map.csv", "mimeType": "text/csv", "buffer": data.encode()}
        )

    upload("bad")
    studio.get_by_role("alert").wait_for()
    upload(example)
    # The fixed-audit panel also identifies its input as an imported CSV.
    studio.get_by_text("Imported CSV · 300 mm · 213 measurement sites", exact=False).wait_for()
    result = json.loads(download("Export analysis"))
    assert len(result["analysis"]["selection"]) == 36
    assert result["analysis"]["strategy"] == "information"
    assert result["designOrder"] == "y then x ascending"
    lines = example.splitlines()
    upload("\n".join([lines[0], *reversed(lines[1:])]))
    reversed_input = json.loads(download("Export analysis"))
    assert reversed_input["rows"] == result["rows"][::-1]
    ordered, flipped = result["analysis"], reversed_input["analysis"]
    assert flipped["selection"] == [212 - i for i in ordered["selection"]]
    for field in ("predicted", "weights", "residuals", "cv"):
        assert flipped[field] == ordered[field][::-1]
    assert flipped["planning"] == ordered["planning"]
    upload(example)
    assert json.loads(download("Export analysis")) == result
    studio.get_by_role("button", name="Run fixed audit", exact=True).click()
    audit = json.loads(download("Export fixed audit"))
    assert audit["source"] == "Imported CSV" and audit["rows"] == result["rows"]
    reserved = {r["index"] for r in audit["audit"]}
    assert len(reserved) == 42 and len(audit["results"]) == 27
    for fit in audit["results"]:
        assert reserved.isdisjoint(fit["selection"])
        assert {r["index"] for r in fit["residuals"]} == reserved
    studio.get_by_role("combobox", name="Audit split", exact=True).select_option("317")
    studio.get_by_role("combobox", name="Audit metric", exact=True).select_option("p95")
    studio.get_by_role("button", name="Inspect audit at 60 marks").click()
    other_audit = json.loads(download("Export fixed audit"))
    assert other_audit["audit"] != audit["audit"] and other_audit["selectedBudget"] == 60
    assert other_audit["metric"] == "p95" and other_audit["seed"] == 317
    comparison = studio.get_by_text("Compare all five audit splits", exact=True)
    comparison.click()
    splits = json.loads(download("Export split comparison"))
    assert splits["rows"] == audit["rows"] and splits["budget"] == 60
    assert splits["unique"] == 138 and splits["metric"] == "p95"
    assert (splits["leastShared"], splits["mostShared"]) == (6, 11)
    assert len(splits["splits"]) == 5
    assert splits["splits"][3]["results"] == [
        r for r in other_audit["results"] if r["budget"] == 60
    ]
    comparison.click()
    studio.get_by_label("Plan to confirm").select_option("coverage")
    studio.get_by_label("Refit RMS limit (nm)").fill("2.75")
    studio.get_by_role("button", name="Lock 60 fit marks").click()
    saved_plan = download("Export locked plan")
    fingerprint = sha256(saved_plan.encode()).hexdigest()
    assert json.loads(saved_plan)["rows"] == result["rows"]
    geometry = studio.get_by_text("How much does each fit mark affect precision?", exact=True)
    geometry.click()
    predictions = json.loads(download("Export plan geometry"))
    assert predictions["planSha256"] == fingerprint
    assert len(predictions["sites"]) == 42 and len(predictions["omissions"]) == 60
    assert predictions["full"]["peak"] >= predictions["full"]["pooled"] > 0
    assert (
        studio.get_by_role("region", name="Single fit mark omissions").locator("tbody tr").count()
        == 5
    )
    geometry.click()
    marks = download("Export required marks").splitlines()
    assert marks[0] == "x_mm,y_mm,role" and len(marks) == 1 + 60 + len(other_audit["audit"])
    later = studio.get_by_label("Later wafer CSVs")

    def shifted_csv(shift):
        lines = example.splitlines()
        out = [lines[0]]
        for line in reversed(lines[1:]):
            x, y, dx, dy = line.split(",")
            out.append(f"{x},{y},{float(dx) + shift},{dy}")
        return {
            "name": f"wafer-{shift}.csv",
            "mimeType": "text/csv",
            "buffer": "\n".join(out).encode(),
        }

    later.set_input_files([shifted_csv(0)])
    studio.get_by_text("Identical measurements", exact=False).wait_for()
    later.set_input_files([shifted_csv(3), shifted_csv(-2)])
    check = json.loads(download("Export confirmation"))
    assert check["protocol"]["budget"] == 60 and check["protocol"]["seed"] == 317
    assert check["planSha256"] == fingerprint
    assert check["protocol"]["limit"] == 2.75 and check["protocol"]["strategy"] == "coverage"
    assert len(check["results"]) == 2
    first, second = check["results"]
    assert abs(first["transfer"]["biasX"] - second["transfer"]["biasX"] - 5) < 1e-9
    assert abs(first["refit"]["rms"] - second["refit"]["rms"]) < 1e-9
    profile = check["siteResiduals"]
    assert profile["wafers"] == 2 and profile["marks"] == len(other_audit["audit"])
    assert abs(profile["transfer"]["variationRms"] - 2.5) < 1e-9
    assert profile["refit"]["variationRms"] < 1e-9
    review = studio.get_by_text("Compare residuals at the same marks across wafers", exact=True)
    review.click()
    table = studio.get_by_role("region", name="Largest reserved-site errors")
    assert table.locator("tbody tr").count() == 10
    studio.get_by_label("Residual model").select_option("transfer")
    studio.get_by_label("Rank reserved marks by").select_option("variationRms")
    assert table.locator("tbody tr td:nth-child(5)").all_inner_texts() == ["2.5000"] * 10
    studio.get_by_label("Residual model").select_option("refit")
    assert table.locator("tbody tr td:nth-child(5)").all_inner_texts() == ["0.0000"] * 10
    review.click()
    studio.get_by_role("button", name="Inspect wafer 2", exact=True).click()
    studio.get_by_role("heading", name="Wafer 2 · reserved marks").wait_for()
    later.set_input_files([shifted_csv(3), shifted_csv(3)])
    studio.get_by_text("Previous confirmation retained.", exact=False).wait_for()
    studio.get_by_role("heading", name="Wafer 2 · reserved marks").wait_for()
    assert json.loads(download("Export confirmation")) == check
    studio.get_by_role("button", name="Inspect audit at 36 marks").click()
    assert not studio.get_by_role("button", name="Export confirmation").count()
    assert not later.count()
    assert json.loads(download("Export analysis"))["analysis"] == result["analysis"]
    studio.get_by_label("Site selection").select_option("coverage")
    panel = json.loads(download("Export analysis"))
    assert panel["analysis"]["strategy"] == "coverage"
    common = panel["commonHoldout"]
    assert len(common["scores"]) == 3 and common["indices"]
    assert all(
        len(item["selection"]) == 36 and set(item["selection"]).isdisjoint(common["indices"])
        for item in common["scores"]
    )
    studio.get_by_label("Study budget").select_option("28")
    studio.get_by_role("combobox", name="Simulated field", exact=True).select_option("2")
    studio.get_by_role("button", name="Use Space filling").click()
    changed = json.loads(download("Export analysis"))
    assert changed["rows"] == result["rows"] and changed["source"] == "Imported CSV"
    assert len(changed["analysis"]["selection"]) == 28
    assert changed["analysis"]["strategy"] == "coverage"
    studio.get_by_role("heading", name="Replay the largest RMS", exact=False).wait_for()
    assert not studio.get_by_text("Replay disagrees", exact=False).count()
    simulated = json.loads(download("Export simulation study"))
    assert simulated["active"] == "coverage" and simulated["scenario"] == "Edge noise"
    assert simulated["budget"] == 28 and len(simulated["study"]["rows"]) == 648
    assert len(simulated["comparison"]) == 3 and simulated["sample"]["rows"] != result["rows"]
    # Reopen in a fresh view and reject a corrupt model without losing the batch.
    go("Transistors", "Transistor model verification")
    go("Overlay", "Wafer overlay")

    def open_plan(contents):
        studio.get_by_label("Open locked plan", exact=True).set_input_files(
            {"name": "plan.json", "mimeType": "application/json", "buffer": contents.encode()}
        )

    open_plan(saved_plan)
    studio.get_by_text(fingerprint, exact=True).wait_for()
    assert download("Export locked plan") == saved_plan
    assert studio.get_by_role("combobox", name="Audit split", exact=True).input_value() == "317"
    assert studio.get_by_label("Site budget", exact=True).input_value() == "60"
    assert (
        studio.get_by_role("combobox", name="Site selection", exact=True).input_value()
        == "coverage"
    )
    later.set_input_files([shifted_csv(3), shifted_csv(-2)])
    assert json.loads(download("Export confirmation")) == check
    edited = json.loads(saved_plan)
    edited["protocol"]["frozen"]["x"][0] += 1
    open_plan(json.dumps(edited, ensure_ascii=False, separators=(",", ":")) + "\n")
    studio.get_by_text("Current data retained.", exact=False).wait_for()
    assert json.loads(download("Export confirmation")) == check
    for n in [36, 60]:
        studio.get_by_role("button", name=f"Inspect audit at {n} marks").click()
        assert not later.count()
    go("Transistors", "Transistor model verification")
    studio.get_by_role("combobox", name="Transistor", exact=True).select_option("4")
    sweep = json.loads(download("Export sweep"))
    assert sweep["rows"][-1][0] == -6
    go("Diodes", "Junction characterization")
    assert ".model SPECTRA_D D(" in download("Export SPICE model")
    assert json.loads(download("Export fit"))["fit"]["n"] == 81
    studio.get_by_label("Bench trace").select_option("sb560_forward")
    upload(download("Export readings"), "Import forward CSV")
    studio.get_by_text("49 of 120 finite points", exact=False).wait_for()
    go("Diffraction", "Powder diffraction")
    fit = json.loads(download("Export diffraction fit"))
    assert (
        set(fit["selected"].split(" + ")) == {"AlN", "GaN"} and abs(fit["offsetDeg"] - 0.15) < 1e-7
    )
    upload(download("Export scan CSV"), "Import 2θ scan")
    studio.get_by_text("Imported scan", exact=False).first.wait_for()
    assert json.loads(download("Export diffraction fit"))["source"] == "Local scan"
    lines = download("Export scan CSV").splitlines()
    upload("\n".join([lines[0], *lines[161:1352]]), "Import 2θ scan")
    studio.get_by_text("13.00–72.50°", exact=False).first.wait_for()
    cropped = json.loads(download("Export diffraction fit"))
    assert len(cropped["input"]) == 1191 and cropped["axis"]["min"] == 13
    studio.get_by_role("button", name="Ga2O3 · in library", exact=False).first.click()
    ref = json.loads(download("Export diffraction fit"))
    assert ref["source"] == "opXRD" and ref["experimentalSource"]["structureFormula"] == "Ga2O3"
    for mode in ["opxrd", "repeat", "omit"]:
        studio.get_by_label("Structure library").select_option(mode)
        result = json.loads(download("Export diffraction fit"))
        assert result["referenceMode"] == mode and result["screen"]["cutoff"] > 0.8
        if mode != "opxrd":
            assert all(
                c["sourceFile"] != ref["experimentalSource"]["file"] for c in result["candidates"]
            )
        if mode == "omit":
            assert all(c["formula"] != "Ga2O3" for c in result["candidates"])
    go("SEM metrology", "SEM linewidth metrology")
    result = json.loads(download("Export SEM analysis"))
    assert abs(result["model"]["withheld"] - 0.36498156) < 1e-6
    assert len(json.loads(download("Export sensitivity sweep"))["rows"]) == 48
    studio.get_by_text("Does trimming change the conclusion?", exact=True).click()
    changes = studio.get_by_role("region", name="Paired changes in held-out reduction")
    assert changes.locator("tbody tr").first.locator("td").all_text_contents()[:4] == [
        "50",
        "12",
        "12",
        "0",
    ]
    studio.get_by_label("Compare with full field").select_option(label="128 px from each end")
    assert changes.locator("tbody tr").nth(2).locator("td").all_text_contents()[:4] == [
        "70",
        "12",
        "0",
        "7",
    ]
    calibration = studio.get_by_text(
        "Does the calibration change the linewidth ordering?", exact=True
    )
    calibration.click()
    widths = studio.get_by_role("region", name="Linewidth by calibration", exact=True)
    first_row = widths.locator("tbody tr").first.locator("td")
    first_row.first.wait_for()
    assert first_row.all_text_contents()[:4] == ["50", "240", "227.82", "241.74"]
    studio.get_by_role("slider", name="Calibration comparison threshold").press("Home")
    assert first_row.all_text_contents()[2:4] == ["245.29", "260.14"]
    comparison = json.loads(download("Export calibration comparison"))
    assert len(comparison["frames"]) == 4
    assert all(len(f["rows"]) == 31 for f in comparison["frames"])
    assert all(r["narrower"] == r["settings"] == 62 for r in comparison["adjacent"])
    calibration.click()
    assert json.loads(download("Export SEM analysis")) == result
    studio.get_by_label("Bath exposure").select_option("0")
    studio.get_by_role("button", name="Hide edges").click()
    assert json.loads(download("Export SEM analysis"))["measurement"]["vertical"]
    studio.get_by_label("Trim each end").select_option("128")
    assert json.loads(download("Export SEM analysis"))["endTrim"] == 128
    import base64

    original = json.loads((ROOT / "services/analysis/app/research/atlas/sem.json").read_bytes())[
        "images"
    ][1]
    studio.get_by_label("Open local grating").set_input_files(
        {"name": "local.bmp", "mimeType": "image/bmp", "buffer": base64.b64decode(original["bmp"])}
    )
    studio.get_by_label("Bottom margin").fill("60")
    studio.get_by_label("Manual scale").fill("6.5")
    local = json.loads(download("Export SEM analysis"))
    assert local["input"] == {"local": "local.bmp"} and local["pixel_nm"] == 6.5
    proof = local["imageProof"]
    assert proof["fileSha256"] == original["sha256"]
    assert (proof["width"], proof["height"]) == (640, 480)
    assert len(proof["rgbaSha256"]) == 64
    studio.get_by_text("Verify this image locally", exact=True).click()
    studio.get_by_text("python -m research.replay_sem", exact=False).wait_for()
    go("SKY130", "SKY130 terminal measurements")
    geometry = json.loads(download("Export geometry test"))
    assert geometry["study"]["overall"]["n"] == 452
    assert geometry["example"]["gain"] > 0
    sensitivity = json.loads(download("Export transfer sensitivity"))
    assert len(sensitivity["visibleMatches"]) == 4 and sensitivity["severe"] == 3
    studio.get_by_role("combobox", name="Predicted amplitude cap").select_option("0")
    assert json.loads(download("Export transfer sensitivity"))["severe"] == 4
    studio.get_by_role("button", name="Open native-device failure").click()
    studio.get_by_text("Error multiplied by", exact=False).first.wait_for()
    assert json.loads(download("Export geometry test"))["example"]["gain"] < -1000
    studio.get_by_role("button", name="Open missed failure").click()
    studio.get_by_text("Zero-body check · Passed").wait_for()
    missed = json.loads(download("Export geometry test"))["example"]
    assert missed["before"]["gain"] > 0 and missed["gain"] < -10
    studio.get_by_role("button", name="Open positive example").click()
    first_pair = json.loads(download("Export terminal analysis"))
    assert len(first_pair["source"]["sha256"]) == 2 and first_pair["analysis"]["prediction"]
    select = studio.get_by_role("combobox", name="Device pair")
    if tokens:
        assert select.locator("option").count() == 519
        select.select_option("517")
        studio.get_by_role("heading", name="Measurement pair").wait_for()
        studio.get_by_role("heading", name="pfet_", exact=False).first.wait_for()
        if capture is not None:
            from playwright.sync_api import expect

            expect(select).to_have_value("517", timeout=30000)
            # Verify the service-only example before comparing the same embedded
            # measurement and re-import sequence as in the portable run.
            remote = json.loads(download("Export terminal analysis", shared=False))
            assert "pfet_" in remote["source"]["path"]
            select.select_option("172")
    else:
        assert select.locator("option").count() == 7
        select.select_option("172")
    other = json.loads(download("Export terminal analysis"))
    assert first_pair["source"]["sha256"] != other["source"]["sha256"]
    inputs = [
        {
            "name": k + ".mdm",
            "mimeType": "text/plain",
            "buffer": download(k + " sweep MDM").encode(),
        }
        for k in ["Gate", "Drain"]
    ]
    studio.get_by_label("Local MDM pair").set_input_files(inputs)
    studio.get_by_role("heading", name="Local IC-CAP pair", exact=True).wait_for()
    actual = json.loads(download("Export terminal analysis"))
    assert actual["intersections"] == other["intersections"]
    assert actual["fileSha256"] == other["source"]["sha256"]
    assert actual["source"] == "Local IC-CAP files"
    studio.get_by_text("Verify this terminal analysis", exact=True).click()
    studio.get_by_text("python -m research.replay_sky", exact=False).wait_for()
    studio.get_by_label("Local MDM pair").set_input_files([inputs[0], inputs[0]])
    studio.get_by_text("Previous pair retained.", exact=False).wait_for()
    assert json.loads(download("Export terminal analysis")) == actual
    studio.get_by_role("combobox", name="Drain sweep").select_option("1")
    assert json.loads(download("Export terminal analysis"))["selected"] == 1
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
        check_study_tables(p, studio)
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
    parser.add_argument(
        "--standalone",
        action="store_true",
        help="Test the built Next.js server with the runtime services instead of the dev server",
    )
    parser.add_argument(
        "--replay-reports",
        action="store_true",
        help="Recompute crystal, wafer and SEM downloads with NumPy and Pillow",
    )
    args = parser.parse_args()
    if (args.stack or args.live_only or args.standalone) and not args.db:
        parser.error("--db is required for a live session")

    def browser_run(*params):
        reports = [] if args.replay_reports else None
        with sync_playwright() as tool:
            browser = tool.chromium.launch(
                executable_path=str(args.browser.resolve()) if args.browser else None
            )
            try:
                capture = [] if reports is not None and len(params) == 1 else None
                exercise(browser, *params, capture=capture, reports=reports)
            finally:
                browser.close()
        if reports is not None:
            from research.tests.replay_downloads import replay

            replay(reports)

    if not args.live_only:
        browser_run(args.file.resolve().as_uri())
    if args.db:
        if not shutil.which("node") or not args.db.is_file():
            raise ValueError("Node and extracted database required")
        with live(args.db, args.stack, args.standalone) as params:
            with urllib.request.urlopen(params[0], timeout=90) as r:
                assert r.status == 200
            browser_run(*params)


if __name__ == "__main__":
    main()
