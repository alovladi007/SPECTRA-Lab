"""Run the real dashboard research page against a temporary loopback API.

This exercises the page component, browser auth header, router and downloads.
The optional loopback proxy tests the Next.js handlers. smoke_studio.py also
exercises the full Next.js shell.
"""

import json
import os
import socket
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from threading import Thread

import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse, HTMLResponse

from playwright.sync_api import sync_playwright

WEB = Path(__file__).resolve().parents[2] / "apps/web"
ENTRY = """
import React from 'react'
import { createRoot } from 'react-dom/client'
import ResearchPage from './src/app/dashboard/research/page'
createRoot(document.getElementById('app')).render(<ResearchPage />)
"""


@contextmanager
def next_handlers(origin, work, esbuild):
    bundle = Path(work) / "proxy.cjs"
    port = Path(work) / "proxy.port"
    subprocess.run(
        [
            esbuild.resolve(),
            "--bundle",
            "--platform=node",
            "--external:next/server",
            "--outfile=" + str(bundle),
        ],
        cwd=WEB,
        input=Path(__file__).with_name("mounted_proxy.mjs").read_bytes(),
        check=True,
    )
    env = dict(os.environ, ANALYSIS_INTERNAL_URL=origin, NODE_PATH=str(WEB / "node_modules"))
    with subprocess.Popen(["node", bundle, port], cwd=WEB, env=env) as proxy:
        try:
            deadline = time.monotonic() + 15
            while not port.exists() or not port.stat().st_size:
                if proxy.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError("Local Next.js handler test failed to start")
                time.sleep(0.02)
            yield f"http://127.0.0.1:{int(port.read_text())}"
        finally:
            proxy.terminate()
            try:
                proxy.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proxy.kill()


def exercise(router, token, work, executable, esbuild, proxy=False, comparison=None):
    app = FastAPI()
    app.include_router(router)
    bundle = Path(work) / "research.js"
    subprocess.run(
        [
            esbuild.resolve(),
            "--bundle",
            "--minify",
            "--loader=tsx",
            "--target=es2022",
            '--define:process.env.NODE_ENV="production"',
            "--outfile=" + str(bundle),
        ],
        cwd=WEB,
        input=ENTRY,
        text=True,
        check=True,
    )
    page_html = (
        '<!doctype html><meta charset="utf-8"><link rel="stylesheet" href="/research.css">'
        '<main id="app"></main><script src="/research.js"></script>'
    )
    errors = []
    requests = set()
    expected_denials = []
    if comparison:
        refresh = "Bearer " + comparison[2]["refresh_token"]
        expected_denials = [
            ("/api/v1/research/status", None),
            ("/api/v1/research/status", refresh),
            ("/api/v1/research/record/agm003195681/family", None),
        ]

    def run(origin):
        if comparison:
            from research.tests.compare_exports import compare_exports

            compare_exports(origin, executable, *comparison)
            assert not expected_denials, "Missing unauthenticated preflight check"
        else:
            browse(origin, executable, token, errors)

    @app.get("/dashboard/research")
    def dashboard():
        return HTMLResponse(page_html)

    @app.get("/research.js")
    def script():
        return FileResponse(bundle)

    @app.get("/research.css")
    def style():
        return FileResponse(bundle.with_suffix(".css"))

    @app.middleware("http")
    async def verify_viewer(request, call_next):
        response = await call_next(request)
        path = request.url.path
        if path.startswith("/api/v1/research/"):
            requests.add(path)
            if request.headers.get("authorization") != "Bearer " + token:
                probe = (path, request.headers.get("authorization"))
                if (
                    request.method == "GET"
                    and response.status_code == 401
                    and probe in expected_denials
                ):
                    expected_denials.remove(probe)
                    return response
                errors.append("Missing viewer authorization on " + path)
            if response.status_code != 200:
                errors.append((path, response.status_code))
        return response

    server = uvicorn.Server(uvicorn.Config(app, log_level="warning", ws="none"))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        origin = f"http://127.0.0.1:{sock.getsockname()[1]}"
        thread = Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 10
            while not server.started:
                if not thread.is_alive() or time.monotonic() > deadline:
                    raise RuntimeError("Local test server failed to start")
                time.sleep(0.01)
            if proxy:
                with next_handlers(origin, work, esbuild) as forwarded:
                    run(forwarded)
                print("Verified requests through Next.js GET and POST handlers")
            else:
                run(origin)
        finally:
            server.should_exit = True
            thread.join(timeout=10)
    assert not thread.is_alive()
    assert not errors, errors
    root = "/api/v1/research"
    expected = {
        "/status",
        "/screen",
        "/atlas/family_study",
        "/atlas/secom_feedback",
        "/atlas/overlay_study",
        "/atlas/screening",
        "/sky130/517",
    }
    if not comparison:
        expected.update({
            "/atlas/phase_risk",
            "/atlas/phase_triage",
            "/atlas/phase_transfer",
            "/atlas/phase_calibration",
            "/atlas/phase_alternatives",
        })
    assert {root + path for path in expected} <= requests
    assert any(path.endswith("/family") for path in requests)
    if comparison:
        print(f"Compared Studio downloads via {len(requests)} authenticated API paths")
    else:
        print(f"Mounted browser verified six studies via {len(requests)} API paths")


def browse(origin, executable, token, errors):
    with sync_playwright() as tool:
        browser = tool.chromium.launch(
            executable_path=str(executable.resolve()),
            args=[
                "--disable-gpu",
                "--no-zygote",
                "--disable-extensions",
                "--disable-background-networking",
                "--renderer-process-limit=1",
                "--disable-dev-shm-usage",
                "--js-flags=--max-old-space-size=122 --max-semi-space-size=2",
            ],
        )
        try:
            page = browser.new_page(accept_downloads=True)
            page.set_default_timeout(90000)
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.route(
                "**/*",
                lambda route: (
                    route.continue_()
                    if route.request.url.startswith(origin + "/")
                    else route.abort()
                ),
            )
            storage = json.dumps(json.dumps({"access_token": token}))
            page.add_init_script(
                f"if (location.origin === {json.dumps(origin)}) "
                f"localStorage.setItem('auth_tokens', {storage})"
            )
            if os.getenv("SPECTRA_MATERIALS_DIR"):
                from research.tests.check_materials_browser import check as check_materials

                check_materials(page, origin + "/dashboard/research", mounted=True)
            from research.tests.check_phase_browser import exercise as check_phase

            check_phase(page, origin + "/dashboard/research")
            page.set_viewport_size({"width": 1280, "height": 820})
            page.goto(origin + "/dashboard/research", wait_until="domcontentloaded")
            studio = page.locator(".sp-studio")

            def click(label):
                studio.get_by_role("button", name=label, exact=True).click()

            def export(label):
                with page.expect_download() as download:
                    click(label)
                return json.loads(download.value.path().read_bytes())

            studio.locator("h2").wait_for()
            click("Crystal screen")
            studio.get_by_text("Full index mounted", exact=True).wait_for()
            from research.replay_screen import replay

            collection = studio.get_by_role("combobox", name="Collection", exact=True)
            details = studio.get_by_text("How sensitive is this screen to the cutoffs?", exact=True)
            for mode, n, common in (("0", 537, 494), ("1", 22435, 21059)):
                collection.select_option(mode)
                details.click()
                click("Compare one-step changes")
                analysis = export("Export sensitivity")
                assert replay(analysis) == n
                assert len(analysis["sensitivity"]["commonIds"]) == common
                assert export("Export page")["rows"] == analysis["rows"][:30]
                details.click()
                del analysis
            collection.select_option("2")
            assert not details.count()
            click("Search all 5,777,914")
            screen = export("Export page")
            assert len(screen["rows"]) == 30 and "manifest" not in screen
            selected = screen["rows"][0]
            studio.locator("summary").filter(has_text="Compare structures for").first.click()
            click("Load alternatives from full index")
            family = export("Export structure comparison")
            assert family["reference"] == selected["id"]
            members = family["result"]["records"]
            ref = next(r for r in members if r["id"] == selected["id"])
            assert ref["sha256"] == selected["sha256"] and ref["file"] == selected["file"]
            cohorts = export("Export composition study")["cohortComparison"]
            assert cohorts["unlinked"]["n"] == 462557
            from research.replay_sky import replay as replay_sky

            click("SKY130")
            choice = studio.get_by_role("combobox", name="Device pair")
            choice.select_option("517")
            studio.get_by_role("heading", name="pfet_", exact=False).first.wait_for()
            terminal = export("Export terminal analysis")
            replay_sky(terminal)
            assert choice.input_value() == "517"
            assert len(terminal["source"]["sha256"]) == 2
            click("Yield review")
            first = export("Export daily inspection")
            sweep = first["capacitySweep"]["steps"]
            assert len(sweep) == 100
            selected = sweep[first["current"]["capacity"] - 1]
            assert selected["maximumHits"] == 38 and selected["windowMaximum"] == 46
            assert selected["missedFromDailyLimits"] == 8
            assert selected["missedWithinDailyQueues"] == 32
            click("Models")
            comparison = export("Export screening comparison")
            assert len(comparison["list"]) == 2048 and comparison["overlap"] == 141
            changed = set(comparison["view"]["matchingIds"])
            assert len(changed) == 126
            target = next(
                r for r in comparison["list"] if r["id"] in changed and "(" in r["formula"]
            )
            studio.get_by_role("searchbox", name="Find a material").fill(target["id"])
            click("Load screening record " + target["id"])
            candidate = export("Export scores")
            assert candidate["formula"] == target["composition"]
            assert candidate["spaceGroup"] == target["sg"]
            click("Overlay")
            from research.replay_overlay import verify as verify_overlay

            original = export("Export analysis")
            count, held_out = verify_overlay(original)
            assert count == 213 and held_out > 0
            click("Run fixed audit")
            audit = export("Export fixed audit")
            assert len(audit["results"]) == 27
            reserved = {site["index"] for site in audit["audit"]}
            assert all(reserved.isdisjoint(r["selection"]) for r in audit["results"])
            from research.replay_wafer_plan import verify as verify_plan

            click("Lock 36 fit marks")
            with page.expect_download() as saved:
                click("Export locked plan")
            raw = saved.value.path().read_bytes()
            fingerprint, count, held = verify_plan(raw)
            assert (count, held) == (36, 42)
            click("Unlock and clear")
            assert not studio.get_by_label("Later wafer CSVs").count()
            studio.get_by_label("Open locked plan", exact=True).set_input_files(
                {"name": "saved.json", "mimeType": "application/json", "buffer": raw}
            )
            studio.get_by_text(fingerprint, exact=True).wait_for()
            click("Try 8 simulated wafers")
            batch = export("Export confirmation")
            assert len(batch["results"]) == 8
            verify_plan(raw, fingerprint, batch)
            assert export("Export analysis") == original
        finally:
            browser.close()
