"""Exercise the CVD record path on verify_application's disposable loopback stack.

Deliberately insert a *finished* test fixture in the fresh database. Never use
a run-creation endpoint, a task queue, a tool command or a hardware simulator.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import urllib.error
import urllib.parse
import urllib.request
from uuid import uuid4


def telemetry_round_trip(api, analysis, tokens, run, denied):
    from websockets.sync.client import connect
    from websockets.exceptions import InvalidStatus, ConnectionClosedOK

    if not analysis.startswith("http://127.0.0.1:"):
        raise ValueError("Only the disposable analysis service is supported")
    datum = dict(ts=datetime.now(timezone.utc).isoformat(), cvd_run_id=run, rf_power_w=0)
    foreign = dict(datum, cvd_run_id=denied)
    api("/telemetry", foreign, expected=404)
    api("/telemetry/bulk", dict(run_id=denied, data_points=[foreign]), expected=404)
    api("/telemetry/bulk", dict(run_id=run, data_points=[foreign]), expected=422)
    single = api("/telemetry", datum, expected=201)
    assert single["cvd_run_id"] == run and single["rf_power_w"] == 0
    # A tie at the page boundary exercises the (timestamp, UUID) cursor.
    bulk = [dict(datum, rf_power_w=i) for i in range(1, 257)]
    assert api("/telemetry/bulk", dict(run_id=run, data_points=bulk), expected=201)["count"] == 256
    saved = api("/telemetry/run/" + run)
    assert len(saved) == 257 and len({p["id"] for p in saved}) == 257
    assert api("/telemetry/run/" + denied) == []
    url = analysis.replace("http:", "ws:") + "/api/v1/cvd/ws/telemetry/"
    protocol = "spectra.telemetry.v1"

    def stream(record, token):
        return connect(
            url + record,
            subprotocols=[protocol, "bearer." + token],
            open_timeout=15,
            close_timeout=5,
        )

    for record, credential in ((run, tokens["refresh_token"]), (denied, tokens["access_token"])):
        try:
            with stream(record, credential):
                raise AssertionError("Unauthorized stream accepted")
        except InvalidStatus as exc:
            assert exc.response.status_code == 403
    with stream(run, tokens["access_token"]) as socket:
        assert socket.subprotocol == protocol
        assert [json.loads(socket.recv(timeout=15)) for _ in saved] == saved
        try:
            socket.recv(timeout=10)
        except ConnectionClosedOK:
            pass
        else:
            raise AssertionError("Completed stream did not close")
    print("OK CVD record ownership, authenticated telemetry and 257-point replay", flush=True)


def control_alert_round_trip(api):
    prefix = "/api/v1/spc"
    series = api(
        prefix + "/series",
        dict(
            name="SPC verification",
            path="test/spc/width",
            entity_type="run",
            metric="width",
            ctrl_lcl=0,
            ctrl_ucl=10,
            spec_lcl=-1,
            spec_ucl=12,
        ),
        expected=201,
    )
    assert series["ctrl_lcl"] == 0 and series["ctrl_ucl"] == 10
    points = prefix + "/series/" + series["id"] + "/points"
    api(points, {"value": "NaN"}, expected=422)
    result = api(points, {"value": 11}, expected=201)
    assert result["point"]["violations"]["rules"] == ["Rule 1"]
    (alert,) = result["new_alerts"]
    assert alert["opened_at"] and alert["point_id"] == result["point"]["id"]
    assert api(points) == [result["point"]]
    alerts = prefix + "/alerts?series_id=" + series["id"] + "&acknowledged=false"
    assert api(alerts) == [alert]
    url = prefix + "/alerts/" + alert["id"] + "/acknowledge"
    acknowledged = api(url, method="POST")
    assert acknowledged["acknowledged"] and acknowledged["acknowledged_at"]
    assert api(alerts) == []
    assert api(url, method="POST") == acknowledged
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=3) as pool:
        submitted = list(
            pool.map(
                lambda value: api(points, {"value": value}, expected=201)["point"]["id"],
                (4.1, 5.3, 6.2, 4.7, 5.1, 6.0),
            )
        )
    history = list(reversed(api(points)))
    assert len(history) == 7 and set(submitted) == {p["id"] for p in history[1:]}
    for previous, current in zip(history, history[1:]):
        expected = abs(current["value"] - previous["value"])
        assert abs(current["moving_range"] - expected) < 1e-10
    print("OK six concurrent SPC inserts and chronological moving ranges", flush=True)
    print("OK process control first-point Rule 1, alert history and acknowledgement", flush=True)


def sign_in_storage(page, root, user, tokens):
    page.add_init_script(
        "if (location.origin === "
        + json.dumps(root)
        + ") {"
        + "localStorage.setItem('auth_tokens',"
        + json.dumps(json.dumps(tokens))
        + ");"
        + "localStorage.setItem('auth_user',"
        + json.dumps(json.dumps(user))
        + ")}"
    )


def approve_in_browser(root, browser, user, tokens, path, rationale):
    from playwright.sync_api import sync_playwright

    target = root + "/api/v1/cvd" + path + "/approve"
    writes, blocked = [], []
    with sync_playwright() as pw:
        chrome = pw.chromium.launch(executable_path=str(browser), args=["--disable-dev-shm-usage"])
        try:
            page = chrome.new_page(viewport={"width": 390, "height": 840})
            page.set_default_timeout(25000)
            sign_in_storage(page, root, user, tokens)

            def review_only(route):
                request = route.request
                if not request.url.startswith(root + "/"):
                    return route.abort()
                if request.method == "GET":
                    return route.continue_()
                if request.url == target and request.method == "POST" and not writes:
                    writes.append(request.post_data_json)
                    return route.continue_()
                blocked.append((request.method, urllib.parse.urlsplit(request.url).path))
                return route.abort()

            page.route("**/*", review_only)
            page.goto(root + "/cvd/recipes", wait_until="domcontentloaded")
            page.get_by_role("button", name="Review draft", exact=True).click()
            decision = page.get_by_role("button", name="Approve for simulation", exact=True)
            page.get_by_label("Review rationale", exact=True).fill(rationale)
            assert decision.is_disabled()
            page.get_by_role(
                "checkbox", name="I reviewed this revision for simulation only."
            ).check()
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth + 1")
            with page.expect_response(lambda r: r.url == target) as event:
                decision.click()
            assert event.value.status == 200, event.value.status
            page.get_by_text("Approved for simulation", exact=False).first.wait_for()
            assert len(writes) == 1 and not blocked, blocked
            return event.value.json()
        finally:
            chrome.close()


def verify_deposition(root, postgres, browser, *, analysis, ui):
    import psycopg
    from psycopg.types.json import Jsonb
    from playwright.sync_api import sync_playwright

    if not root.startswith("http://127.0.0.1:") or "@127.0.0.1:" not in postgres:
        raise ValueError("Only the disposable local test stack is supported")
    login = root + "/api/v1/lims/auth/login"
    form = urllib.parse.urlencode({"username": "engineer@demo.lab", "password": "eng123"})
    with urllib.request.urlopen(login, form.encode(), timeout=60) as response:
        tokens = json.load(response)
    auth = {"Authorization": "Bearer " + tokens["access_token"], "Content-Type": "application/json"}

    reviewer = urllib.parse.urlencode({"username": "admin@demo.lab", "password": "admin123"})
    with urllib.request.urlopen(login, reviewer.encode(), timeout=60) as response:
        admin_tokens = json.load(response)
    review_auth = {**auth, "Authorization": "Bearer " + admin_tokens["access_token"]}

    def api(path, data=None, method=None, *, expected=200, reviewing=False):
        if path.startswith("/runs") and (data is not None or method):
            raise ValueError("CVD run operations excluded from this test")
        prefix = "" if path.startswith("/api/") else "/api/v1/cvd"
        request = urllib.request.Request(
            root + prefix + path,
            None if data is None else json.dumps(data).encode(),
            headers=review_auth if reviewing else auth,
            method=method,
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as result:
                assert result.status == expected, (path, result.status)
                return json.load(result)
        except urllib.error.HTTPError as exc:
            if exc.code != expected:
                raise AssertionError((path, exc.code, exc.read()[:200])) from None

    user = api("/api/v1/lims/auth/me")
    org = user["organization_id"]
    assert api("/api/pvd/health")["status"] == "healthy"
    assert api("/overview") == []
    tools = api("/instruments")
    assert tools and all(tool["status"] for tool in tools)
    tool = next(t for t in tools if t["status"] == "online")
    state = api(f"/tools/{tool['id']}/status")
    assert state["state"] == "IDLE" and state["current_run_id"] is None
    api(f"/tools/{uuid4()}/status", expected=404)
    mode = api(
        "/process-modes",
        dict(
            name="Local contract test",
            pressure_mode="LPCVD",
            energy_mode="thermal",
            reactor_type="hot_wall",
            chemistry_type="standard",
        ),
        expected=201,
    )
    mode = api("/process-modes/" + mode["id"], {"description": "Test mode"}, "PATCH")
    assert mode["description"] == "Test mode"
    recipe = api(
        "/recipes",
        dict(
            name="Temporary CVD test record",
            process_mode_id=mode["id"],
            film_target="Si",
            thickness_target_nm=45.25,
            uniformity_target_pct=3.2,
            # Typed, disposable application fixture. No run or task endpoint is called.
            temperature_profile=dict(
                zones=[dict(zone=i, setpoint_c=650, ramp_rate_c_per_min=10) for i in (1, 2, 3)],
                soak_time_s=1,
            ),
            gas_flows=dict(
                gases=[dict(name="SiH4", flow_sccm=1, mfc_id="fixture")],
                carrier_gas="N2",
                carrier_flow_sccm=0,
            ),
            pressure_setpoints=dict(
                base_pressure_pa=10, process_pressure_pa=100, throttle_valve_position_pct=45
            ),
            recipe_steps=[dict(step=1, name="Fixture", duration_s=1, action="stabilize")],
            tags=["integration"],
        ),
        expected=201,
    )
    assert recipe["status"] == "draft" and recipe["org_id"] == org
    address = "/recipes/" + recipe["id"]
    assert api(address, dict(description="Edited draft"), "PATCH")["description"] == "Edited draft"
    assert api("/recipes?is_active=true") == []
    admin = api("/api/v1/lims/auth/me", reviewing=True)
    assert admin["id"] != user["id"] and admin["organization_id"] == org
    api(address + "/review", expected=403)
    check = api(address + "/review", reviewing=True)
    reason = "Checked the simulation-only test record"
    decision = dict(
        review_revision=check["review_revision"], rationale=reason, confirm_simulation_only=True
    )
    api(address + "/approve", decision, expected=403)
    api(
        address + "/approve",
        dict(decision, confirm_simulation_only=False),
        expected=422,
        reviewing=True,
    )
    api(address, dict(description="Changed after review"), "PATCH")
    api(address + "/approve", decision, expected=409, reviewing=True)
    check = api(address + "/review", reviewing=True)
    assert check["review_revision"] != decision["review_revision"]
    decision["review_revision"] = check["review_revision"]
    if ui:
        approved = approve_in_browser(root, browser, admin, admin_tokens, address, reason)
    else:
        approved = api(address + "/approve", decision, reviewing=True)
    assert approved["approved_by_id"] == admin["id"] and approved["approval_date"]
    assert approved["approved_revision"] == decision["review_revision"]
    assert approved["approval_rationale"] == reason
    api(address + "/approve", decision, expected=409, reviewing=True)
    api("/process-modes/" + mode["id"], {"variant": "superseded"}, "PATCH", expected=409)
    assert api("/runs") == []
    print(
        "OK simulation approval, role separation, stale revision and duplicate refusal", flush=True
    )
    # Fixtures are confined to the ephemeral database managed by the test runner.
    run = str(uuid4())
    with psycopg.connect(postgres.replace("postgresql+psycopg://", "postgresql://")) as db:
        assert db.info.user == "spectra_test"
        db.execute(
            """INSERT INTO cvd_runs
            (id,organization_id,run_number,cvd_recipe_id,process_mode_id,instrument_id,
             status,operator_id,custom_metadata,duration_seconds)
            VALUES (%s,%s,'CVD-CHECK',%s,%s,%s,'succeeded',%s,%s,0)""",
            (
                run,
                org,
                recipe["id"],
                mode["id"],
                tool["id"],
                user["id"],
                Jsonb(dict(lot_id="CHECK", wafer_ids=["TEST"])),
            ),
        )
        denied = str(uuid4())
        db.execute(
            """INSERT INTO cvd_runs
               (id,organization_id,run_number,cvd_recipe_id,process_mode_id,instrument_id,
                status,operator_id,custom_metadata,duration_seconds)
               SELECT %s,%s,'CVD-OTHER',cvd_recipe_id,process_mode_id,instrument_id,
                      status,operator_id,custom_metadata,duration_seconds
               FROM cvd_runs WHERE id=%s""",
            (denied, uuid4(), run),
        )
    assert api("/recipes?is_active=true")[0]["status"] == "approved"
    api(address, dict(name="Must remain unchanged"), "PATCH", expected=409)
    assert api("/runs?lot_id=CHECK")[0]["wafer_ids"] == ["TEST"]
    assert api("/runs/" + run)["recipe"]["id"] == recipe["id"]
    assert api("/results/run/" + run) == []
    api("/results", dict(run_id=run), expected=422)
    api("/results", dict(run_id=denied, stress_mpa=0), expected=404)
    telemetry_round_trip(api, analysis, tokens, run, denied)
    payload = dict(
        run_id=run,
        wafer_id="TEST",
        thickness_nm=45.25,
        stress_mpa=0.0,
        pass_fail=False,
        defect_count=0,
    )
    stored = api("/results", payload, expected=201)
    assert stored["source"] == "submitted" and stored["film_material"] == "Si"
    api("/results", payload, expected=409)
    api("/results", dict(payload, source="simulated"), expected=422)
    row = api("/results/run/" + run)[0]
    assert (
        row["measurement_timestamp"] is None
        and row["pass_fail"] is False
        and row["defect_count"] == 0
    )
    overview = api("/overview")
    assert (
        len(overview) == 1 and overview[0]["stress"] == 0 and overview[0]["source"] == "submitted"
    )
    now = datetime.now(timezone.utc)
    analysis = api(
        "/analytics",
        dict(
            metric="thickness",
            org_id=org,
            start_date=(now - timedelta(hours=1)).isoformat(),
            end_date=(now + timedelta(hours=1)).isoformat(),
            group_by=["instrument_id"],
            time_bin="1h",
        ),
    )
    assert analysis["data"][0]["value"] == 45.25 and analysis["summary"]["total_count"] == 1
    series = api(
        "/spc/series",
        dict(
            metric_name="thickness",
            process_mode_id=mode["id"],
            instrument_id=tool["id"],
            center_line=45.0,
            lsl=0,
        ),
        expected=201,
    )
    assert series["point_count"] == 0 and series["ucl"] is None and series["lsl"] == 0
    for n in (3, 1, 2):
        point = dict(
            series_id=series["id"],
            timestamp=(now + timedelta(minutes=n)).isoformat(),
            value=n,
            out_of_control=n == 1,
            violation_rules=["fixture"] if n == 1 else [],
        )
        if n != 2:
            point["run_id"] = run
        assert api("/spc/points", point, expected=201)["created_at"] is None
    filtered = "?cvd_recipe_id=" + recipe["id"]
    points = "/spc/points/" + series["id"]
    assert [p["value"] for p in api(points + "?limit=2")] == [2, 3]
    assert [p["value"] for p in api(points + filtered)] == [1, 3]
    stats = api("/spc/series" + filtered)[0]
    assert stats["point_count"] == 2 and stats["violation_count"] == 1 and stats["cpk"] is None
    assert api("/spc/series?recipe_id=" + str(uuid4())) == []
    print("OK CVD SPC scope, chronological limits, zero and null handling", flush=True)
    print(
        "OK PostgreSQL CVD draft, registry, result, overview, analytics and PVD health", flush=True
    )
    assert api("/results/" + stored["id"])["run_id"] == run
    control_alert_round_trip(api)
    with psycopg.connect(postgres.replace("postgresql+psycopg://", "postgresql://")) as db:
        approvals = db.execute(
            """SELECT user_id::text, organization_id::text, details->>'approved_revision'
               FROM audit_logs WHERE resource_type='cvd_recipes'
               AND resource_id=%s AND action='approve_simulation:cvd_recipes'""",
            (recipe["id"],),
        ).fetchall()
        assert approvals == [(admin["id"], org, approved["approved_revision"])]
        row = db.execute(
            """SELECT user_id::text, organization_id::text
               FROM audit_logs WHERE resource_type='cvd_results'
               AND resource_id=%s AND action='create:cvd_results'""",
            (stored["id"],),
        ).fetchall()
        assert row == [(user["id"], org)], (
            "Missing or duplicate audit actor for the submitted result"
        )
    print("OK exactly one CVD result audit entry attributed to the signed-in engineer", flush=True)
    if not ui:
        return

    # Browser coverage uses the same authenticated records and refuses all run writes.
    with sync_playwright() as p:
        web = p.chromium.launch(executable_path=str(browser), args=["--disable-dev-shm-usage"])
        page = web.new_page(viewport={"width": 1280, "height": 860})
        page.set_default_timeout(20000)
        sign_in_storage(page, root, user, tokens)
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        requests = []

        def local_reads(route):
            req = route.request
            url = urllib.parse.urlsplit(req.url)
            if not req.url.startswith(root + "/"):
                route.abort()
            elif url.path.startswith("/api/v1/cvd/") and req.method != "GET":
                requests.append((req.method, url.path))
                route.abort()
            else:
                route.continue_()

        page.route("**/*", local_reads)
        try:
            page.goto(root + "/cvd", wait_until="domcontentloaded")
            page.get_by_text("Mean thickness (nm) · 1 reading", exact=False).wait_for()
            page.get_by_role("combobox", name="Measurement", exact=True).select_option("stress")
            page.get_by_text("Stress (MPa) · 1 reading", exact=False).wait_for()
            page.goto(root + "/cvd/recipes", wait_until="domcontentloaded")
            page.get_by_role("button", name="Copy as draft").click()
            assert page.get_by_label("Film target", exact=False).input_value() == "Si"
            page.get_by_role("button", name="Cancel", exact=True).click()
            page.goto(root + "/cvd/workspace", wait_until="domcontentloaded")
            page.get_by_text("Submitted result", exact=True).wait_for()
            page.get_by_text("0 MPa", exact=True).wait_for()
            page.get_by_text("Fail", exact=True).wait_for()
            page.get_by_role("button", name="Launch Run", exact=True).click()
            page.get_by_text(recipe["name"], exact=True).click()
            page.route(
                "**/cvd/tools/*/status",
                lambda r: r.fulfill(status=503, json={"detail": "test unavailable"}),
            )
            next_button = page.get_by_role("button", name="Next", exact=True)
            next_button.click()
            page.get_by_text(
                "No registered instrument has a confirmed idle status.", exact=True
            ).wait_for()
            assert next_button.is_disabled()
            page.unroute("**/cvd/tools/*/status")
            page.get_by_role("button", name="Refresh status").click()
            instrument = page.get_by_role("button", name=tool["name"], exact=False).first
            instrument.click()
            assert next_button.is_enabled()
            # No step beyond inspection of the registered tool.
            for path in ["/cvd/runs", "/cvd/runs/" + run, "/cvd/results/" + stored["id"]]:
                page.goto(root + path, wait_until="domcontentloaded")
                if path == "/cvd/runs":
                    page.get_by_role("button", name="Show measurements for").first.click()
                page.get_by_text("Submitted result", exact=True).first.wait_for()
            page.set_viewport_size({"width": 390, "height": 844})
            for path in ["/cvd", "/cvd/workspace", "/cvd/recipes"]:
                page.goto(root + path, wait_until="domcontentloaded")
                page.get_by_role("heading", level=1).first.wait_for()
                page.wait_for_timeout(500)
                assert page.evaluate("document.documentElement.scrollWidth <= innerWidth + 1"), path
            assert not errors, errors[:2]
            assert not requests, requests
            print(
                "OK CVD source labels, saved values, recipe copy, fail-closed registry and mobile layout",
                flush=True,
            )
        except Exception:
            print("Failed CVD page", page.url.split("?")[0], errors[:2], flush=True)
            print(page.locator("body").inner_text()[:500], flush=True)
            raise
        finally:
            web.close()
