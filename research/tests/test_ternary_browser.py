"""Exercise MaterialExplorer offline, in isolation or in an existing Studio preview."""

import argparse
import json
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
ATLAS = ROOT / "services/analysis/app/research/atlas"


def panel(folder):
    # Build the actual Materials tab with only its three local data files.
    entry = """
    import React from 'react'
    import {createRoot} from 'react-dom/client'
    import {MaterialExplorer} from './src/app/dashboard/research/MaterialExplorer'
    import './src/app/dashboard/research/studio.css'
    import data from '../../services/analysis/app/research/atlas/materials.json'
    import ternary from '../../services/analysis/app/research/atlas/ternary.json'
    import structures from '../../services/analysis/app/research/atlas/structures.json'
    const unexpected=()=>{throw Error('Unexpected external action')}
    createRoot(document.getElementById('test')).render(
      <MaterialExplorer data={data} ternary={ternary} structures={structures}
        offline imports={[]} setImports={unexpected} fetcher={unexpected} open={unexpected}/>
    )
    """
    subprocess.run(
        [
            "esbuild",
            "--bundle",
            "--loader=tsx",
            "--target=es2022",
            '--define:process.env.NODE_ENV="production"',
            "--outfile=" + str(folder / "panel.js"),
        ],
        cwd=ROOT / "apps/web",
        text=True,
        input=entry,
        check=True,
    )
    html = folder / "index.html"
    html.write_text(
        '<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
        '<link rel="stylesheet" href="panel.css"><main class="sp-studio">'
        '<section id="test" class="sp-work"></section></main><script src="panel.js"></script>'
    )
    return html


def exercise(page, path, width):
    atlas = json.loads((ATLAS / "ternary.json").read_bytes())
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.goto(path.resolve().as_uri())
    page.locator(".sp-studio").wait_for()
    navigation = page.get_by_role("navigation", name="Research areas")
    if navigation.count():
        navigation.get_by_role("button", name="Materials search", exact=True).click()

    def button(name):
        return page.get_by_role("button", name=name, exact=True)

    def fits():
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")

    button("Binary diagrams").click()
    page.get_by_label("Binary system").wait_for()
    button("Ternary diagrams").click()
    panel = page.locator(".sp-tern-result")
    phases = panel.locator(".sp-tern-phase")
    selector = page.get_by_label("Ternary system")
    assert selector.input_value() == "Cu-In-Se"
    assert phases.count() == 3
    fits()
    with page.expect_download() as info:
        button("Export decomposition").click()
    record = json.loads(info.value.path().read_bytes())
    assert record["source"] == atlas["source"]
    assert record["schema"] == "spectra.ternary.decomposition.v1"
    assert record["amounts"] == [25, 30, 45]
    assert record["mixture"]["massError"] <= 1e-10
    assert record["mixture"]["boundError"] <= 1e-9
    assert [row[:5] for row in record["rows"]] == atlas["systems"]["Cu-In-Se"]["rows"]
    assert record["facets"] == atlas["systems"]["Cu-In-Se"]["facets"]
    assert [round(p["weight"], 5) for p in record["mixture"]["phases"]] == [0.1, 0.3, 0.6]
    for element in ("Cu", "In", "Se"):
        page.get_by_label(element + " atom amount").fill("0")
    assert panel.get_by_role("alert").is_visible()
    assert not button("Export decomposition").count()
    assert not phases.count()
    page.get_by_label("Cu atom amount").fill("-1")
    assert "nonnegative" in panel.get_by_role("alert").inner_text()
    button("Use CuInSe2").press("Enter")
    assert phases.count() == 1 and "-0.41421" in panel.inner_text()
    plot = page.locator(".sp-tern-plot")
    box = plot.bounding_box()
    tap = plot.tap if width < 600 else plot.click
    tap(position={"x": box["width"] * 0.5, "y": box["height"] * 0.71})
    assert page.get_by_label("Cu atom amount").input_value() != "1"
    button("Cu").press("Enter")
    assert phases.count() == 1
    assert page.get_by_label("Se atom amount").input_value() == "0"
    for key, data in atlas["systems"].items():
        selector.select_option(key)
        assert 1 <= phases.count() <= 3
        assert page.get_by_role("region", name="Ternary formation energies").locator(
            "tbody tr"
        ).count() == len(data["rows"])
        fits()
    selector.select_option("Al-Ga-N")
    assert phases.count() == 2
    assert all("50.00%" in p.inner_text() for p in phases.all())
    button("Compare GaN").click()
    page.get_by_role("heading", name="Materials search", exact=True).wait_for()
    assert not errors, errors
    print(f"Ternary diagrams passed at {width}px")


if __name__ == "__main__":
    from playwright.sync_api import sync_playwright

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("browser")
    parser.add_argument("preview", type=Path, nargs="?")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder, sync_playwright() as manager:
        preview = args.preview or panel(Path(folder))
        browser = manager.chromium.launch(
            executable_path=args.browser, args=["--disable-dev-shm-usage", "--disable-gpu"]
        )
        for w in (1240, 360):
            page = browser.new_page(
                viewport={"width": w, "height": 820},
                accept_downloads=True,
                has_touch=w < 600,
                is_mobile=w < 600,
                offline=True,
            )
            exercise(page, preview, w)
            page.close()
        browser.close()
