"""Smoke-test public material search, diagram math, exports and 3D handoffs."""

import argparse
import json
from pathlib import Path
from playwright.sync_api import expect, sync_playwright


def check(page, url, mounted=False):
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.set_default_timeout(90000)
    page.goto(url)

    def button(name):
        return page.get_by_role("button", name=name, exact=True)

    def export(name):
        with page.expect_download() as event:
            button(name).click()
        return json.loads(event.value.path().read_bytes())

    def fits():
        assert page.evaluate("document.documentElement.scrollWidth<=window.innerWidth")

    button("Materials search").click()
    page.get_by_role("region", name="Material calculations").wait_for()
    comparison = export("Export results page")
    assert all(not r.get("error") for r in comparison["groups"])
    assert {r["composition"] for g in comparison["groups"] for r in g["rows"]} == {"As1Ga1"}
    if mounted:
        assert all(g["scope"] == "mount" for g in comparison["groups"])
    fits()
    button("Binary diagrams").click()
    page.get_by_label("Binary system", exact=True).select_option("Ga-N")
    page.get_by_label("N atom fraction").press("ArrowRight")
    diagram = export("Export phase diagram")
    assert abs(diagram["mixture"]["x"] - 0.401) < 1e-6
    assert abs(diagram["mixture"]["energy"] + 0.6668121 * 0.802) < 1e-7
    fits()
    button("Compare GaN").click()
    page.get_by_role("region", name="Material calculations").wait_for()
    page.get_by_label("Formula", exact=True).fill("Ga0")
    button("Search materials").click()
    page.get_by_role("alert").wait_for()
    button("GaAs").click()
    page.get_by_role("region", name="Material calculations").wait_for()
    if mounted:
        match = next(g for g in comparison["groups"] if g["source"] == "mp")["rows"][0]
        button(match["id"]).click()
    else:
        match = {"id": "JVASP-1174"}
        button(match["id"]).click()
    button("View crystal structure").click()
    page.get_by_role("heading", name="Crystal structures", exact=True).wait_for()
    expect(page.locator(".sp-crystal")).to_contain_text(match["id"], timeout=20000)
    packet = export("Export structure study")
    assert packet["source"]["id"] == match["id"]
    fits()
    assert not errors, errors
    print("Materials browser passed", page.viewport_size, match["id"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("browser")
    p.add_argument("preview", type=Path)
    args = p.parse_args()
    with sync_playwright() as tool:
        browser = tool.chromium.launch(
            executable_path=str(Path(args.browser).resolve()),
            args=["--disable-dev-shm-usage", "--disable-gpu"],
        )
        for width in (1280, 375):
            page = browser.new_page(viewport={"width": width, "height": 852}, accept_downloads=True)
            check(page, args.preview.resolve().as_uri())
            page.close()
        browser.close()
