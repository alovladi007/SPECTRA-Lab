"""Run browser interactions and replay exported Discovery reports on two display widths."""

import argparse
import re
from pathlib import Path

from research.discovery import MODEL, verify
from research.discovery_replay import replay
from research.replay_numeric import read_json


def run(page, path, data):
    errors = []
    page.on("pageerror", lambda msg: errors.append(str(msg)))
    page.set_default_timeout(45000)
    page.goto(path.resolve().as_uri())
    page.locator(".sp-studio").wait_for()
    areas = page.get_by_role("navigation", name="Research areas")
    if areas.count():
        areas.get_by_role("button", name=re.compile("discover", re.I)).click()
    page.get_by_role("heading", name="Formation energy by composition").wait_for()

    def button(label):
        return page.get_by_role("button", name=label, exact=True)

    def check_width():
        page.wait_for_function("document.documentElement.scrollWidth <= window.innerWidth")

    def download(label):
        with page.expect_download() as event:
            button(label).click()
        return replay(read_json(event.value.path().read_bytes()), data)

    check_width()
    button("Zoom to shortlist").click()
    check_width()
    button("Show full range").click()
    search = download("Export candidate search")
    assert (search["hits"], search["ridgeHits"]) == (19, 5)
    page.get_by_label("Must contain").select_option("Yb")
    page.get_by_text("No held-out formula", exact=False).wait_for()
    assert download("Export candidate search")["candidates"] == []
    button("Reset search").click()
    page.get_by_label("Must contain").select_option("O")
    page.get_by_label("Exclude element").select_option("Li")
    page.get_by_label("Distinct elements").select_option("3")
    page.get_by_label("System coverage goal").select_option("95")
    page.get_by_label("Review budget").press("Home")
    changed = download("Export candidate search")
    assert len(changed["candidates"]) == 1 and changed["interval"]["level"] == 95
    button("Explore substitutions →").click()
    check_width()
    page.get_by_label("Starting formula").fill("He")
    page.get_by_role("alert").wait_for()
    assert button("Export substitutions").count() == 0
    page.get_by_label("Starting formula").fill("O6Ga4")
    page.get_by_label("Element to replace").select_option("Ga")
    page.get_by_label("Target formation energy").press("End")
    virtual = download("Export substitutions")
    assert virtual["initial"]["key"] == "Ga2O3" and virtual["targetMeV"] == 0
    assert len(virtual["alternatives"]) == 82
    if "general" in data:
        assert virtual["ranking"] == "general"
        page.get_by_label("Ranking model").select_option("graph")
        screened = download("Export substitutions")
        assert screened["ranking"] == "graph"
        assert screened["alternatives"] != virtual["alternatives"]
    page.get_by_role("region", name="Virtual substitution candidates").get_by_role(
        "button"
    ).first.click()
    assert page.get_by_label("Starting formula").input_value() != "O6Ga4"
    button("Model checks").click()
    check_width()
    assert download("Export model and checks")["modelSHA256"] == data["modelSHA256"]
    grid = download("Export target comparison")
    assert grid["decisions"] == 340
    button("-1.500").click()
    assert page.get_by_label("Review budget").input_value() == "20"
    assert page.get_by_label("Must contain").input_value() == ""
    assert not errors, errors


if __name__ == "__main__":
    from playwright.sync_api import sync_playwright

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("browser")
    parser.add_argument("preview", type=Path)
    args = parser.parse_args()
    atlas = verify(read_json(MODEL.read_bytes()))
    with sync_playwright() as manager:
        browser = manager.chromium.launch(
            executable_path=args.browser, args=["--disable-dev-shm-usage"]
        )
        for w in (1280, 375):
            page = browser.new_page(viewport={"width": w, "height": 820}, accept_downloads=True)
            run(page, args.preview, atlas)
            page.close()
            print(f"Discovery browser checks passed at {w}px")
        browser.close()
