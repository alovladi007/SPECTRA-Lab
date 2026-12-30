"""Exercise a built studio or an isolated quantum bundle with local Chromium."""

import argparse
import csv
import io
import json
import re
from pathlib import Path

from research.quantum_replay import replay


def exercise(page, url):
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.set_default_timeout(90000)
    page.goto(url)

    def button(label):
        return page.get_by_role("button", name=label, exact=True)

    def export(label):
        with page.expect_download() as pending:
            button(label).click()
        return pending.value.path().read_bytes()

    page.locator(".sp-tabs, .sp-heading").first.wait_for()
    if page.locator(".sp-tabs").count():
        page.locator(".sp-tabs").get_by_role("button", name=re.compile("Quantum")).click()
    page.get_by_role("heading", name="Quantum simulation", exact=True).wait_for()

    def layout():
        page.wait_for_function("document.documentElement.scrollWidth<=window.innerWidth")
        assert not errors, errors

    layout()
    spectra = page.get_by_role("img", name=re.compile("Silicon Kohn"))
    spectra.wait_for()
    density = page.get_by_label("Self-consistent density")
    refined = density.count() > 0
    assert refined, "Expected the released density refinement"
    if refined:
        assert density.input_value() == "28"
        density.select_option("8")
        original = json.loads(export("Export quantum run"))
        assert original["settings"]["densityMesh"] == 8
        assert abs(original["calculation"]["edge"]["gap_eV"] - 0.6048739) < 1e-7
        replay(original)
        density.select_option("16")
        button("Restore silicon defaults").click()
        assert density.input_value() == "28"
    page.get_by_label("Zoom to band edges").check()
    page.get_by_label("Electronic broadening σ").press("Home")
    page.get_by_label("Wave vector k").press("Home")
    button("Γ at point 28").click()
    assert page.get_by_label("Wave vector k").input_value() == "28"
    button("Conduction minimum").click()
    assert page.get_by_label("Wave vector k").input_value() == "54"
    button("Lattice vibrations").click()
    page.get_by_role("img", name=re.compile("Silicon phonon")).wait_for()
    page.get_by_label("Displacement pair").select_option("1")
    if refined:
        page.get_by_role("table", name="Harmonic heat capacity sampling").wait_for()
    page.get_by_label("Temperature", exact=True).press("End")
    page.get_by_label("Uniform atomic mass").press("End")
    page.get_by_label("Wave vector q").press("End")
    layout()
    raw = export("Export quantum run")
    packet = json.loads(raw)
    replay(packet)
    assert packet["settings"]["temperature"] == 1200
    assert packet["settings"]["mass_u"] == 31
    assert packet["settings"]["displacement"] == 1
    assert packet["settings"]["sigmaMeV"] == 40
    rows = list(csv.reader(io.StringIO(export("Path CSV").decode())))
    assert len(rows) == 122
    assert float(rows[-1][-1]) == packet["calculation"]["frequencies_THz"][-1][-1]
    columns = list(csv.reader(io.StringIO(export("DOS CSV").decode())))
    assert columns[0][1] == "states_per_eV_cell"
    assert float(columns[40][1]) == packet["calculation"]["electronic"]["perUnit"][39]
    button("Restore silicon defaults").click()
    assert page.get_by_label("Temperature", exact=True).input_value() == "300"
    opener = page.get_by_label("Reopen a quantum run locally")
    opener.set_input_files({"name": "run.json", "mimeType": "application/json", "buffer": raw})
    page.get_by_text("Recomputed the saved run", exact=False).wait_for()
    assert page.get_by_label("Temperature", exact=True).input_value() == "1200"
    packet["calculation"]["edge"]["gap_eV"] = -100
    opener.set_input_files(
        {"name": "bad.json", "mimeType": "application/json", "buffer": json.dumps(packet).encode()}
    )
    page.get_by_text("could not be reproduced", exact=False).wait_for()
    assert page.get_by_label("Temperature", exact=True).input_value() == "1200"
    button("Convergence").click()
    page.get_by_label("Energy and gap tolerance").press("Home")
    series = page.get_by_role("table", name="Silicon convergence series")
    series.wait_for()
    assert series.evaluate(
        "table=>table.parentElement.scrollHeight<=table.parentElement.clientHeight"
    )
    assert "28³" in series.locator("tbody tr").last.inner_text()
    if refined:
        page.get_by_role("img", name=re.compile("Logarithmic energy")).wait_for()
        page.get_by_role("table", name="Silicon cutoff comparison").wait_for()
        page.get_by_role("table", name="Gamma to X resolution").wait_for()
        page.get_by_role("table", name="Silicon matched paths").get_by_role(
            "button", name="12³"
        ).click()
        button("Electronic bands").click()
        assert density.input_value() == "12"
        selected = json.loads(export("Export quantum run"))
        assert selected["settings"]["toleranceMeV"] == 1
        replay(selected)
    layout()
    button("Candidate checks").click()
    page.get_by_label("Candidate cell").select_option(index=1)
    page.get_by_label("Imaginary frequency threshold").press("End")
    candidate = json.loads(export("Export candidate check"))
    assert len(candidate["points"]) == 8 and candidate["threshold_THz"] == 1
    for point in candidate["points"]:
        assert point["persistent"] == all(f < -1 for f in point["minima"])
    layout()
    if refined:
        button("Reference cells").click()
        choice = page.get_by_label("Reference semiconductor")
        page.get_by_label("Reference tolerance").press("End")
        page.get_by_label("Reference broadening σ").press("Home")
        saved = None
        for i, name in enumerate(("JVASP-8158", "JVASP-91")):
            choice.select_option(str(i))
            button("Valence maximum").click()
            page.get_by_label("Zoom to band edges").check()
            page.get_by_label("Reference wave vector k").press("End")
            button("Conduction minimum").click()
            data = export("Export reference run")
            packet = json.loads(data)
            assert replay(packet)["reference"] == name
            assert packet["settings"] == dict(sigmaMeV=40, toleranceMeV=50)
            path = list(csv.reader(io.StringIO(export("Path CSV").decode())))
            assert len(path) == 122 and all(len(row) == 12 for row in path)
            density_rows = list(csv.reader(io.StringIO(export("DOS CSV").decode())))
            assert all(len(row) == 2 for row in density_rows)
            if i == 0:
                saved = data
            layout()
        page.get_by_label("Reference tolerance").press("Home")
        selector = page.get_by_label("Reopen a reference run locally")
        selector.set_input_files(
            {"name": "reference.json", "mimeType": "application/json", "buffer": saved}
        )
        page.get_by_text("Recomputed the saved run", exact=False).wait_for()
        assert choice.input_value() == "0"
        assert page.get_by_label("Reference tolerance").input_value() == "50"
        selector.set_input_files({"name": "si.json", "mimeType": "application/json", "buffer": raw})
        page.get_by_text("does not match a reference", exact=False).wait_for()
        assert choice.input_value() == "0"
        layout()
        if button("View reference structure").count():
            button("View reference structure").click()
            library = page.get_by_label("Structure library")
            library.wait_for()
            assert library.input_value() == "JVASP-8158"
            layout()


if __name__ == "__main__":
    from playwright.sync_api import sync_playwright

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("html", type=Path)
    parser.add_argument("--browser", type=Path)
    args = parser.parse_args()
    with sync_playwright() as p:
        options = {"executable_path": str(args.browser.resolve())} if args.browser else {}
        browser = p.chromium.launch(headless=True, **options)
        try:
            for width in (1280, 375):
                page = browser.new_page(viewport={"width": width, "height": 820})
                exercise(page, args.html.resolve().as_uri())
                page.close()
                print("Verified quantum workbench at width", width)
        finally:
            browser.close()
