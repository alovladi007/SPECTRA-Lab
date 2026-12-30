"""Exercise MOS plots and replay downloaded studies in desktop and phone layouts."""

import argparse
import csv
from io import StringIO
from pathlib import Path

from research.replay_numeric import read_json
from research.tcad import replay


def run(page, path):
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.set_default_timeout(30000)
    page.goto(path.resolve().as_uri())
    page.locator(".sp-studio").wait_for()
    jump = page.get_by_role("combobox", name="Research area", exact=True)
    areas = page.get_by_role("navigation", name="Research areas")
    if jump.is_visible():
        jump.select_option(label="MOS capacitor")
    elif areas.count():
        areas.get_by_role("button", name="MOS capacitor").click()
    page.get_by_role("heading", name="Silicon MOS capacitor", exact=True).wait_for()

    def button(text):
        return page.get_by_role("button", name=text, exact=True)

    def slider(text):
        return page.get_by_role("slider", name=text, exact=True)

    def download(label):
        with page.expect_download() as event:
            button(label).click()
        return event.value.path().read_bytes()

    def check_width():
        page.wait_for_function("document.documentElement.scrollWidth <= window.innerWidth")

    check_width()
    gate = slider("Gate bias")
    assert float(gate.input_value()) == 0.85
    button("Flat band").click()
    assert float(gate.input_value()) == -0.15
    button("Nearest threshold").click()
    assert float(gate.input_value()) == 0.775
    button("Charge").click()
    sweep = page.get_by_role("img", name="Charge versus gate bias", exact=False)
    sweep.click(position={"x": 5, "y": 60})
    assert float(gate.input_value()) == -1.65
    page.locator(".sp-warning").wait_for()
    button("n-type").click()
    slider("Doping log₁₀ (cm⁻³)").press("Home")
    slider("Oxide thickness").press("End")
    gate.press("End")
    slider("Flat-band voltage").press("End")
    assert float(gate.input_value()) == 1.35
    page.get_by_label("Silicon mesh").select_option("192")
    button("Response").click()
    slider("Inspect depth").press("End")
    assert slider("Inspect depth").input_value() == "192"
    button("Space charge").click()
    page.get_by_role("img", name="Space charge versus depth inside silicon").wait_for()
    button("Field").click()
    page.get_by_role("img", name="Field versus depth inside silicon").click(
        position={"x": 4, "y": 70}
    )
    assert slider("Inspect depth").input_value() == "0"
    button("Nearest threshold").click()
    check_width()
    data = read_json(download("Export MOS study"))
    replay(data)
    assert data["stack"] == dict(substrate="n", logDoping=14, oxideNm=30, flatBandV=0.5, cells=192)
    assert abs(data["selected"]["point"]["gateV"] - data["sweep"]["thresholdV"]) < 0.01251
    rows = list(csv.DictReader(StringIO(download("Sweep CSV").decode())))
    assert len(rows) == 121
    for csv_row, expected in zip(rows, data["sweep"]["rows"]):
        assert float(csv_row["cap_F_m2"]) == expected["cap_F_m2"]
        assert float(csv_row["gateV"]) == expected["gateV"]
        assert float(csv_row["referenceSurfaceV"]) == expected["exact"]["surfaceV"]
    page.get_by_text("Model, validity and references", exact=True).click()
    assert page.locator("details[open] a").count() == 6
    region = page.get_by_role("region", name="Mesh convergence")
    if region.evaluate("e=>e.scrollWidth>e.clientWidth+1"):
        button("Next columns in Mesh convergence").click()
        assert region.evaluate("e=>e.scrollLeft>0")
        button("Previous columns in Mesh convergence").click()
    check_width()
    button("Reset MOS stack").click()
    assert float(gate.input_value()) == 0.85
    assert page.get_by_label("Silicon mesh").input_value() == "384"
    assert button("p-type").get_attribute("aria-pressed") == "true"
    assert not errors, errors


if __name__ == "__main__":
    from playwright.sync_api import sync_playwright

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("browser")
    parser.add_argument("preview", type=Path)
    args = parser.parse_args()
    with sync_playwright() as manager:
        browser = manager.chromium.launch(
            executable_path=args.browser, args=["--disable-dev-shm-usage"]
        )
        for w in (1280, 375):
            page = browser.new_page(viewport={"width": w, "height": 820}, accept_downloads=True)
            run(page, args.preview)
            page.close()
            print(f"MOS capacitor browser checks passed at {w}px")
        browser.close()
