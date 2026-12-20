"""Exercise the bundled UI and replay its downloads at desktop and phone widths."""

import json
import subprocess
import tempfile
from argparse import ArgumentParser
from pathlib import Path

from playwright.sync_api import sync_playwright

from research.phase_bounds import replay as verify_bounds
from research.phase_concordance import replay as verify_order
from research.replay_phase_calibration import replay as verify_calibration
from research.replay_phase_transfer import replay as verify_transfer
from research.replay_phase_risk import replay
from research.replay_phase_triage import replay as verify_ranking


def exercise(page, url):
    page.set_default_timeout(90000)
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(url)

    def button(label):
        return page.get_by_role("button", name=label, exact=True)

    button("Phase sensitivity").click()
    page.get_by_role("heading", name="Phase sensitivity", exact=True).wait_for()

    def download():
        with page.expect_download() as pending:
            button("Export phase study").click()
        return replay(json.loads(pending.value.path().read_bytes()))

    first = download()
    assert first["window"] == 50 and first["example"] and first["settings"]["kind"] == "mixed"
    for width in (1280, 375):
        page.set_viewport_size({"width": width, "height": 820})
        page.wait_for_function("document.documentElement.scrollWidth<=window.innerWidth")
        assert page.get_by_role("img", name="Mixed outcome share", exact=False).count() == 1
    button("Inspect 0 meV window").click()
    page.get_by_label("Elements in formula").select_option(label="5+")
    page.get_by_label("Screening rule").select_option(value="2")
    zero = download()
    assert zero["window"] == 0 and zero["elements"] == "5+" and zero["rule"]["gapMin"] == 3
    page.get_by_label("Energy above minimum").select_option(value="6")
    button("All pass (2+)").click()
    page.get_by_label("Elements in formula").select_option(value="-1")
    page.get_by_label("Example composition").select_option(index=1)
    page.locator(".sp-work summary").click()
    page.get_by_role("region", name="Outcome transitions", exact=True).wait_for()
    changed = download()
    assert changed["window"] == 100 and changed["settings"]["kind"] == "agree"
    assert all(r["result"] == "Pass" for r in changed["example"] if r["inside"])
    button("Conflict prediction").click()
    page.get_by_role("heading", name="Conflict prediction", exact=True).wait_for()
    page.wait_for_function("document.documentElement.scrollWidth<=window.innerWidth")
    page.get_by_label("Compositions to review").press("Home")
    with page.expect_download() as pending:
        button("Export conflict review").click()
    packet = json.loads(pending.value.path().read_bytes())
    assert verify_ranking(packet)["capacity"] == 1
    assert packet["result"]["capacity"] == 1 and packet["rank"] == 1
    assert abs(packet["selected"]["score"] - packet["calculation"]["score"]) < 1e-10
    page.get_by_label("Compositions to review").press("End")
    page.get_by_label("Rank in model selection").press("End")
    page.locator(".sp-work summary").click()
    page.get_by_role("region", name="Log odds contributions", exact=True).wait_for()
    button("Window transfer").click()
    page.get_by_role("heading", name="Window transfer", exact=True).wait_for()
    for width in (375, 1280):
        page.set_viewport_size({"width": width, "height": 820})
        page.wait_for_function("document.documentElement.scrollWidth<=window.innerWidth")
        page.get_by_label("Transfer window").select_option("10")
        page.get_by_label("Mixture weighting").select_option("25")
        page.get_by_text("414 of 1,957", exact=True).wait_for()
        page.get_by_text("7.36%", exact=True).wait_for()
    with page.expect_download() as pending:
        button("Export window study").click()
    export = pending.value.path()
    payload = json.loads(export.read_bytes())
    assert payload["window"] == 10 and payload["scale"] == 25
    subprocess.run(
        ["node", "research/tests/test_phase_witness.mjs", str(export)],
        check=True,
        cwd=Path(__file__).resolve().parents[2],
    )
    button("Eligible cohorts").click()
    for width in (1280, 375):
        page.set_viewport_size({"width": width, "height": 820})
        page.wait_for_function("document.documentElement.scrollWidth<=window.innerWidth")
        page.get_by_label("Test cohort").select_option("all")
        page.get_by_label("Cohort window").select_option("25")
        page.get_by_text("706 of 1,683", exact=True).wait_for()
        page.get_by_label("Test cohort").select_option("common")
        page.get_by_label("Cohort window").select_option("5")
        page.get_by_text("263 of 905", exact=True).wait_for()
        page.get_by_label("Test cohort").select_option("new")
        assert page.get_by_label("Cohort window").input_value() == "100"
        page.get_by_text("111 fail only that limit", exact=False).wait_for()
        page.get_by_label("Calculation weights").select_option("2")
    with page.expect_download() as pending:
        button("Export cohort study").click()
    cohort = json.loads(pending.value.path().read_bytes())
    selected = verify_transfer(cohort)
    assert selected["cohort"] == "new" and selected["window"] == 100
    assert selected["method"] == 2 and selected["n"] == 265
    page.get_by_text("Trace this cohort to source calculations", exact=True).click()
    page.get_by_text("The CSV covers 265 compositions", exact=False).wait_for()
    page.wait_for_function("document.documentElement.scrollWidth<=window.innerWidth")
    button("Calibration").click()
    page.get_by_role("heading", name="Calibration", exact=True).wait_for()
    for width in (375, 1280):
        page.set_viewport_size({"width": width, "height": 820})
        page.get_by_label("Calibration predictor").select_option("model")
        page.get_by_label("Calibration window").select_option("25")
        page.get_by_text("41.22%", exact=True).wait_for()
        page.get_by_label("Calibration window").select_option("100")
        page.get_by_text("58.95%", exact=True).wait_for()
        page.get_by_text("0.20955", exact=True).wait_for()
        page.get_by_label("Calibration predictor").select_option("constant")
        page.get_by_label("Calibration predictor").select_option("spaceGroup")
        page.get_by_role("img", name="Mean error by window for Space group", exact=False).wait_for()
        page.wait_for_function("document.documentElement.scrollWidth<=window.innerWidth")
        with page.expect_download() as pending:
            button("Export calibration CSV").click()
        comparison = verify_calibration(pending.value.path().read_text(encoding="utf-8"))
        assert comparison["window"] == 100 and comparison["predictor"] == "spaceGroup"
    button("Gap ordering").click()
    page.get_by_role("heading", name="Gap ordering", exact=True).wait_for()
    chart = page.get_by_role("img", name="Signed optB88-vdW contrast", exact=False)
    assert chart.count() == 1
    for width in (375, 1280):
        page.set_viewport_size({"width": width, "height": 820})
        page.wait_for_function("document.documentElement.scrollWidth<=window.innerWidth")
        page.get_by_label("Linked composition").select_option("Cl1K1")
        page.get_by_text("JVASP-8586", exact=True).wait_for()
        page.get_by_text("-0.0220", exact=True).wait_for()
        page.get_by_label("Geometry agreement").select_option("all")
        page.get_by_label("Minimum PBE separation").select_option("0.5")
        page.get_by_label("Formation window").select_option("50")
        page.get_by_label("Linked composition").select_option("F2Hg1")
        page.get_by_text("JVASP-1591", exact=True).wait_for()
        with page.expect_download() as pending:
            button("Export gap comparison").click()
        order = json.loads(pending.value.path().read_bytes())
        assert order["selected"] == "F2Hg1" and verify_order(order)["n"] == 53
        button("Restore primary settings").click()
        page.get_by_text("97.01%", exact=True).wait_for()
    with page.expect_download() as pending:
        button("Export gap comparison").click()
    assert verify_order(json.loads(pending.value.path().read_bytes()))["opt"]["same"] == 243
    button("Mixture bounds").click()
    page.get_by_role("heading", name="Mixture bounds", exact=True).wait_for()
    for width in (1280, 375):
        page.set_viewport_size({"width": width, "height": 820})
        page.wait_for_function("document.documentElement.scrollWidth<=window.innerWidth")
        page.get_by_text("274 can cross the threshold", exact=True).wait_for()
        page.get_by_label("Mixture window").select_option("50")
        assert page.get_by_label("Energy tolerance").input_value() == "0"
        page.get_by_label("Mixture window").select_option("10")
        page.get_by_label("Energy tolerance").select_option("25")
        page.get_by_label("Weight rule").select_option("0")
        button("Next 50").click()
        page.get_by_text("51–100 of 1,957", exact=True).wait_for()
        button("Previous 50").click()
        page.get_by_label("Mixture composition").select_option(index=3)
        key = page.get_by_label("Mixture composition").input_value()
        page.get_by_label("Find reduced key").fill("NoMatches!")
        assert not button("Export mixture bounds").count()
        page.get_by_label("Find reduced key").fill(key)
        page.get_by_label("Mixture composition").select_option(key)
        with page.expect_download() as pending:
            button("Export mixture bounds").click()
        bounds = json.loads(pending.value.path().read_bytes())
        assert bounds["settings"] == dict(window=10, radius=25, scale=0)
        assert bounds["selected"] == key and verify_bounds(bounds)["conflicts"][1] == 414
        button("Reset mixture").click()
    button("Population study").click()
    button("Export phase study").wait_for()
    assert not errors, errors
    print("Verified phase screen, mobile layout, transitions and thirteen downloads")
    return cohort


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("browser", type=Path)
    parser.add_argument("html", type=Path)
    parser.add_argument(
        "--database", type=Path, help="Expand and independently reduce the downloaded cohort"
    )
    args = parser.parse_args()
    with sync_playwright() as tool:
        browser = tool.chromium.launch(
            executable_path=str(args.browser.resolve()),
            args=["--disable-gpu", "--disable-dev-shm-usage", "--renderer-process-limit=1"],
        )
        try:
            cohort = exercise(browser.new_page(), args.html.resolve().as_uri())
        finally:
            browser.close()

    if args.database:
        from research.phase_transfer_rows import audit
        from research.tests.test_phase_transfer_rows import verify_csv

        with tempfile.TemporaryDirectory() as work:
            output = Path(work) / "cohort.csv"
            result = audit(args.database, cohort, output)
            summary = result["csv"]
            counts = next(
                r for r in result["failureModes"] if r["window"] == 100 and r["cohort"] == "new"
            )
            assert counts["beyondFailHull"] == counts["rowsBeyond50"] == 301
            assert counts["hullOnly"] == 111 and counts["both"] == 154
            verify_csv(output, cohort, summary)
            assert summary["rows"] == 566
            print("Verified 566 source calculations behind the 265 downloaded compositions")
