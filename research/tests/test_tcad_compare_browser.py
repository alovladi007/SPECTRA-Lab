"""Offline checks of the isolated MOS component using its own simulated sweep as a control."""

import argparse
from pathlib import Path
import subprocess

from research.replay_numeric import read_json
from research.tcad_compare import replay

WEB = Path(__file__).resolve().parents[2] / "apps/web"
FOLDER = WEB / "src/app/dashboard/research"


def bundle(esbuild):
    return subprocess.check_output(
        [
            str(esbuild.resolve()),
            "--bundle",
            "--loader=tsx",
            '--define:process.env.NODE_ENV="production"',
            "--log-level=error",
        ],
        input="""
        import React from 'react'
        import {createRoot} from 'react-dom/client'
        import {Tcad} from './src/app/dashboard/research/Tcad'
        createRoot(document.querySelector('.sp-work')).render(<Tcad/>)
        """,
        text=True,
        cwd=WEB,
    )


def run(page, script):
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("request", lambda req: errors.append(req.url) if req.url.startswith("http") else None)
    page.set_default_timeout(10000)
    page.set_content('<div class="sp-studio"><div class="sp-work"></div></div>')
    page.add_style_tag(content=(FOLDER / "studio.css").read_text())
    page.add_script_tag(content=script)

    def download(label):
        with page.expect_download() as capture:
            page.get_by_role("button", name=label, exact=True).click()
        return read_json(capture.value.path().read_bytes())

    def check_width():
        page.wait_for_function("document.documentElement.scrollWidth <= window.innerWidth")

    simulation = download("Export MOS study")
    rows = simulation["sweep"]["rows"]
    table = "gate_V,cap_F_m2\n" + "".join(f"{r['gateV']},{r['cap_F_m2']}\n" for r in rows)
    box = page.get_by_role("region", name="Local C–V comparison")
    export = "Export C–V comparison"
    confirm = box.get_by_role("checkbox")
    box.get_by_label("Local C–V CSV").set_input_files(
        {"name": "simulation-control.csv", "mimeType": "text/csv", "buffer": table.encode()}
    )
    confirm.wait_for()
    assert not box.get_by_role("button", name=export).count()
    confirm.check()
    box.get_by_role("img").wait_for()
    check_width()
    report = download(export)
    assert report["simulation"] == simulation
    assert report["input"]["csv"] == table
    assert report["comparison"]["sweeps"][0]["stats"]["rmse_F_m2"] == 0
    replay(report, original=table.encode())
    box.get_by_role("button", name="Next rows").click()
    box.get_by_role("button", name="Previous rows").click()

    # Convert the same simulation to pF over 10,000 µm² and reverse direction.
    sequence = [0, 1, 1, 2, 3, 3, 2, 1, 0]
    raw = "gate_V,cap_pF\n" + "".join(
        f"{rows[i]['gateV']},{rows[i]['cap_F_m2'] * 10000}\n" for i in sequence
    )
    editor = box.get_by_label("Paste C–V CSV")
    editor.fill(raw)
    assert not confirm.is_checked()
    box.get_by_role("alert").wait_for()
    box.get_by_label("Active gate area (µm²)").fill("10000")
    confirm.check()
    box.get_by_label("Readings").select_option("repeated")
    assert box.locator("tbody tr").count() == 2
    box.get_by_label("Measured sweep").select_option("1")
    assert box.locator("tbody tr").count() == 4
    check_width()
    second = download(export)
    replay(second, original=raw.encode(), area_um2=10000)
    passes = second["comparison"]["sweeps"]
    assert [p["direction"] for p in passes] == ["forward", "reverse"]
    assert all(p["stats"]["rmse_F_m2"] < 1e-15 for p in passes)
    page.get_by_role("slider", name="Flat-band voltage").press("End")
    box.get_by_role("status").wait_for()
    assert not box.get_by_role("img").count()
    assert all(p["stats"] is None for p in replay(download(export))["sweeps"])
    editor.fill("gate_V,cap_F_m2\n0,NaN")
    box.get_by_role("alert").wait_for()
    assert not box.get_by_role("button", name=export).count()
    box.get_by_role("button", name="Clear measurements").click()
    assert not editor.input_value() and not confirm.count()
    for data in (b"", b"\xef\xbb\xbf", b"\xff\xfe"):
        box.get_by_label("Local C–V CSV").set_input_files(
            {"name": "invalid-control.csv", "mimeType": "text/csv", "buffer": data}
        )
        box.get_by_role("alert").wait_for()
        assert not box.get_by_role("button", name=export).count()
        box.get_by_role("button", name="Clear measurements").click()
    check_width()
    assert not errors, errors


if __name__ == "__main__":
    from playwright.sync_api import sync_playwright

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("browser", type=Path)
    parser.add_argument("esbuild", type=Path)
    args = parser.parse_args()
    script = bundle(args.esbuild)
    with sync_playwright() as manager:
        browser = manager.chromium.launch(executable_path=str(args.browser.resolve()))
        for width in (1100, 375):
            page = browser.new_page(viewport={"width": width, "height": 840}, offline=True)
            run(page, script)
            page.close()
            print(f"Isolated MOS simulation control passed at {width}px")
        browser.close()
