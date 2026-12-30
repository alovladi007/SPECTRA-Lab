"""Check model choice, review budgets, interval tables and exact study download."""

import argparse
import json
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

from research.sources import ATLAS


def check(page, url):
    study = json.loads((ATLAS / "lm_transfer.json").read_bytes())
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.set_default_timeout(60000)
    page.goto(url + "#area=models", wait_until="domcontentloaded")
    region = page.get_by_role("region", name="Language model transfer")
    region.get_by_role("heading", name="Gap ranking on new chemical systems").wait_for()
    model = region.get_by_label("Transfer model")
    budget = region.get_by_label("Transfer review budget")
    for key, report in study["models"].items():
        model.select_option(key)
        for size, expected in report["reviews"].items():
            budget.select_option(size)
            expect(region).to_contain_text(f"{expected['expected_hits']:.1f} hits among")
    region.get_by_text("Compare rankings with paired intervals", exact=True).click()
    table = region.get_by_role("table", name="Paired performance differences")
    expect(table.locator("tbody tr")).to_have_count(4)
    model.select_option("combined")
    budget.select_option("10")
    region.locator("summary").filter(has_text="Calibration and reliability").click()
    expect(
        region.get_by_role("img", name="Predicted probability against observed rate")
    ).to_be_visible()
    for width in (1360, 375):
        page.set_viewport_size({"width": width, "height": 840})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth+1")
        with page.expect_download() as event:
            region.get_by_role("button", name="Export transfer study").click()
        obj = json.loads(event.value.path().read_bytes())
        assert obj.pop("view") == {"model": "combined", "reviewPercent": 10}
        assert obj == study
    assert not errors, errors
    print("Verified four methods, six budgets, paired intervals and both exact exports")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("browser", type=Path)
    p.add_argument("preview", type=Path)
    args = p.parse_args()
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=str(args.browser.resolve()))
        try:
            check(browser.new_page(accept_downloads=True), args.preview.resolve().as_uri())
        finally:
            browser.close()
