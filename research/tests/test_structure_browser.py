"""Exercise site selection, defects and four downloads on the same Studio preview."""

import argparse
import json
from pathlib import Path


def exercise(page, path, width):
    page.set_default_timeout(45000)
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.goto(path.resolve().as_uri())
    area = page.get_by_role("navigation", name="Research areas")
    page.locator(".sp-studio").wait_for()
    if area.count():
        area.get_by_role("button", name="Crystal structures", exact=True).click()
    page.get_by_role("heading", name="Crystal structures", exact=True).wait_for()
    work = page.locator(".sp-crystal")

    def button(label):
        return work.get_by_role("button", name=label, exact=True)

    def export(label):
        with page.expect_download() as info:
            button(label).click()
        return info.value.path().read_bytes()

    def load(name, data):
        work.locator("input[type=file]").set_input_files(
            dict(name=name, mimeType="text/plain", buffer=data)
        )

    def fits():
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")

    fits()
    assert work.get_by_label("Structure library").locator("option").count() == 94
    assert work.get_by_label("Selected site").input_value() == "14"
    assert work.get_by_text("109.471°").count() == 1
    rotation = work.get_by_label("Crystal rotation")
    initial = int(rotation.input_value())
    rotation.press("ArrowRight")
    assert int(rotation.input_value()) == initial + 1
    button("Reset camera").click()
    assert int(rotation.input_value()) == initial
    work.locator('g[data-site="15"]').first.click()
    assert work.get_by_label("Selected site").input_value() == "15"
    work.get_by_label("Selected site").select_option("14")
    button("Neighbors").click()
    button("Create vacancy").click()
    assert work.get_by_label("Repeat a").is_disabled()
    work.get_by_label("Selected site").select_option("15")
    work.get_by_label("Replace Si").select_option("P")
    button("Substitute").click()
    work.get_by_label("Neighbor B").select_option("2")
    fits()
    study = export("Export structure study")
    data = json.loads(study)
    assert (data["vacancies"], data["substitutions"]) == (1, 1)
    assert len(data["structure"]["species"]) == 15
    assert data["measurement"]["b"] == 2
    poscar = export("Export POSCAR")
    assert b"_atom_site_fract_x" in export("Export CIF")
    assert len(export("Export contacts").splitlines()) == len(data["neighbors"]) + 1
    button("Original cell").click()
    load("study.json", study)
    work.get_by_role("status").wait_for()
    assert json.loads(export("Export structure study")) == data
    data["volume"] += 1
    load("invalid.json", json.dumps(data).encode())
    work.get_by_role("alert").wait_for()
    assert export("Export structure study") == study
    load("POSCAR", poscar)
    work.get_by_role("status").wait_for()
    local = json.loads(export("Export structure study"))
    assert local["source"]["id"].startswith("local-")
    assert len(local["structure"]["species"]) == 15
    work.get_by_label("Structure library").select_option("JVASP-30")
    work.get_by_label("Repeat b").select_option("3")
    button("Cell").click()
    assert work.get_by_text("GaN", exact=False).count() > 0
    fits()
    assert not errors, errors
    print(f"Crystal structures passed at {width}px")


if __name__ == "__main__":
    from playwright.sync_api import sync_playwright

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("browser")
    parser.add_argument("preview", type=Path)
    args = parser.parse_args()
    with sync_playwright() as manager:
        browser = manager.chromium.launch(
            executable_path=args.browser, args=["--disable-dev-shm-usage", "--disable-gpu"]
        )
        for w in (1280, 375):
            page = browser.new_page(viewport={"width": w, "height": 820}, accept_downloads=True)
            exercise(page, args.preview, w)
            page.close()
        browser.close()
