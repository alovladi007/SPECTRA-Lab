"""Exercise measured HAADF fields, keyboard navigation and downloads on Studio."""

import argparse
import csv
import io
import json
from pathlib import Path


def exercise(page, preview, width):
    from playwright.sync_api import expect
    from research.microscopy import decode, verify

    page.set_default_timeout(45000)
    failures = []
    page.on("pageerror", lambda exc: failures.append(str(exc)))
    page.goto(preview.resolve().as_uri())
    page.locator(".sp-studio").wait_for()
    nav = page.get_by_role("navigation", name="Research areas")
    if nav.count():
        nav.get_by_role("button", name="STEM microscopy", exact=True).click()
    work = page.locator(".sp-micro")
    work.get_by_role("heading", name="STEM microscopy", exact=True).wait_for()

    def button(label):
        return work.get_by_role("button", name=label, exact=True)

    def export(label):
        with page.expect_download() as info:
            button(label).click()
        return info.value.path().read_bytes()

    def fits():
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")

    def origin(x, y):
        expect(work.locator(".sp-micro-meta")).to_contain_text(f"{x}, {y} px")

    fits()
    fields = work.get_by_role("group", name="Measured fields").get_by_role("button")
    assert fields.count() == 6
    assert work.get_by_role("table", name="STEM measurements").get_by_role("row").count() == 7
    origin(100, 100)
    window = button("Position the measurement window")
    window.press("Shift+ArrowRight")
    origin(110, 100)
    window.press("ArrowUp")
    origin(110, 99)
    window.press("Enter")
    origin(100, 100)
    window.click(position={"x": 15, "y": 15})
    origin(0, 0)
    button("Bottom right").click()
    origin(200, 200)
    button("Brightest patch").click()
    origin(116, 200)
    cutoff = work.get_by_label("Robust score cutoff")
    cutoff.press("ArrowRight")
    expect(cutoff).to_have_value("3.25")
    tolerance = work.get_by_label("Assumed pitch tolerance")
    tolerance.press("ArrowRight")
    expect(tolerance).to_have_value("0.5")
    plot = window.locator("canvas")
    sample = "c=>Array.from(c.getContext('2d').getImageData(215,326,1,1).data)"
    page.wait_for_function("""() => {
      const c=document.querySelector('.sp-micro button.sp-micro-frame canvas')
      const pixel=c.getContext('2d').getImageData(215,326,1,1).data
      return pixel[0]>pixel[2]
    }""")
    tinted = plot.evaluate(sample)
    work.get_by_label("Show bright patches").uncheck()
    page.wait_for_function("""() => {
      const c=document.querySelector('.sp-micro button.sp-micro-frame canvas')
      const pixel=c.getContext('2d').getImageData(215,326,1,1).data
      return pixel[0]===pixel[2]
    }""")
    grayscale = plot.evaluate(sample)
    assert tinted != grayscale
    study = verify(json.loads(export("Export STEM study")))
    assert study["settings"] == dict(x=116, y=200, threshold=3.25, tolerancePct=0.5)
    assert study["image"]["id"] == "fig2a"
    pixels = decode(study["image"])
    assert grayscale == [int(pixels[326, 215])] * 3 + [255]
    tiff = export("Export OME-TIFF")
    assert tiff.startswith(b"II*\x00")
    assert b'X="116" Y="200" Width="200" Height="200"' in tiff
    assert tiff.endswith(pixels.tobytes())
    rows = list(csv.DictReader(io.StringIO(export("Export regions").decode())))
    assert len(rows) == 6 and rows[-1]["region"] == "Selection"
    assert rows[-1]["source_x_px"] == "417"
    fields.last.click()
    expect(fields.last).to_have_attribute("aria-pressed", "true")
    origin(100, 100)
    expect(work.get_by_label("Show bright patches")).to_be_checked()
    expect(work.get_by_label("Robust score cutoff")).to_have_value("3")
    work.locator("summary").click()
    expect(work.locator("details")).to_contain_text("Fig6c_Alloy2_peakhardness_HAADF.dm3")
    verify(json.loads(export("Export STEM study")))
    fits()
    assert not failures, failures
    print(f"STEM microscopy passed at {width}px")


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
        for width in (1280, 375):
            page = browser.new_page(viewport={"width": width, "height": 820}, accept_downloads=True)
            exercise(page, args.preview, width)
            page.close()
        browser.close()
