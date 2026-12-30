"""Walk through linked patents, publications, source rows and 3D handoffs."""

import argparse
import json
from pathlib import Path
import re
from playwright.sync_api import expect, sync_playwright


def check(page, url, mounted=False):
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.set_default_timeout(90000)
    page.goto(url)

    def button(label):
        return page.get_by_role("button", name=label, exact=True)

    def packet(name):
        with page.expect_download() as event:
            button(name).click()
        return json.loads(event.value.path().read_bytes())

    def fits():
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")

    def graph():
        page.locator(".sp-studio").wait_for()
        jump = page.get_by_role("combobox", name="Research area", exact=True)
        if jump.is_visible():
            jump.select_option(label="Knowledge graph")
        else:
            button("Knowledge graph").click()
        page.get_by_role("heading", name="Knowledge graph", exact=True).wait_for()

    graph()
    main = page.get_by_role("region", name="Selected record")
    main.get_by_role("heading", name="GaN", exact=True).wait_for()
    fits()
    button("Pin as start").click()
    page.get_by_label("Linked type").select_option("Patent")
    bundle = packet("Export connections")
    assert {e["from"] for e in bundle["edges"]} == {
        "patent:US5880486A",
        "patent:US20140151634A1",
    }
    page.locator(".sp-graph-neighbor").filter(has_text="US5880486A").click()
    assert main.get_by_role("link").get_attribute("href").endswith("/US5880486A/en")
    page.locator(".sp-graph-neighbor").filter(has_text="Light-emitting diode").click()
    path = packet("Export path")
    assert path["start"] == "composition:Ga1N1"
    assert path["selected"] == "device:Light-emitting diode"
    assert len(path["edges"]) == 2 and len(path["nodes"]) == 3
    page.get_by_label("Record type").select_option("Topic")
    page.get_by_label("Search graph").fill("Photonics")
    results = page.locator(".sp-graph-results")
    results.get_by_role("button", name=re.compile("Photonics")).click()
    page.get_by_text("No connection under the current filter.").wait_for()
    page.get_by_label("Include title mentions and publication topics").check()
    assert len(packet("Export path")["edges"]) >= 2
    button("Clear start").click()
    page.get_by_label("Record type").select_option("Material")
    page.get_by_label("Search graph").fill("I2NaNa")
    results.get_by_role("button", name=re.compile("NaI$")).click()
    main.get_by_role("heading", name="NaI", exact=True).wait_for()
    if mounted:
        button("Compare NaI").click()
        page.get_by_role("region", name="Material calculations").wait_for()
        assert page.get_by_label("Formula", exact=True).input_value() == "NaI"
        response = packet("Export results page")
        alex = next(g for g in response["groups"] if g["source"] == "pbe")
        assert alex["scope"] == "mount" and alex["rows"]
        assert all(r["composition"] == "I1Na1" for r in alex["rows"])
        graph()
    else:
        assert not button("Compare NaI").count()
        expect(main).to_contain_text("outside the portable search sample")
    page.get_by_label("Record type").select_option("Material")
    page.get_by_label("Search graph").fill("Na2ZnGe2S6")
    results.get_by_role("button", name=re.compile(r"Na2Zn\(GeS3\)2$")).click()
    page.locator(".sp-graph-neighbor").filter(has_text="agm003228783").click()
    main.get_by_text("Calculation provenance", exact=True).click()
    expect(main).to_contain_text("alexandria_00012.json.bz2")
    expect(main).to_contain_text("Row 12,745")
    fits()
    if mounted:
        assert button("Compare Ge2Na2S6Zn").is_visible()
    parent = packet("Export connections")
    row = next(r for r in parent["nodes"] if r["id"] == parent["selected"])
    assert row["composition"] == "Ge2Na2S6Zn1"
    origin = row["provenance"]
    assert (origin["shard"], origin["ordinal"]) == (12, 12745)
    for key in ("releaseSHA256", "archiveSHA256"):
        assert re.fullmatch(r"[0-9a-f]{64}", origin[key])
    assert sum(e["relation"] == "has composition" for e in parent["edges"]) == 1
    page.get_by_label("Record type").select_option("Calculation")
    page.get_by_label("Search graph").fill("JVASP-1174")
    results.get_by_role("button", name=re.compile(r"JVASP-1174$")).click()
    main.get_by_role("button", name="Inspect cell").click()
    expect(page.locator(".sp-crystal")).to_contain_text("JVASP-1174", timeout=60000)
    graph()
    button("Compare GaN").click()
    page.get_by_role("region", name="Material calculations").wait_for()
    assert page.get_by_label("Formula", exact=True).input_value() == "GaN"
    fits()
    assert not errors, errors
    print("Verified graph traversal and handoffs at", page.viewport_size, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("browser")
    parser.add_argument("preview", type=Path)
    args = parser.parse_args()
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
