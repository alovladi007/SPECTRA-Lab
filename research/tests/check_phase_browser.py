"""Exercise the bundled UI and replay its downloads at desktop and phone widths."""

from argparse import ArgumentParser
from pathlib import Path
import json

from playwright.sync_api import sync_playwright

from research.replay_phase_risk import replay


def exercise(page, url):
    page.set_default_timeout(90000)
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(url)
    button = lambda label: page.get_by_role("button", name=label, exact=True)
    button("Phase sensitivity").click()
    page.get_by_role("heading", name="Phase sensitivity", exact=True).wait_for()

    def download():
        with page.expect_download() as pending:
            button("Export phase study").click()
        return replay(json.loads(pending.value.path().read_bytes()))

    first = download()
    assert first["window"] == 50 and first["example"] and first["settings"]["kind"] == "mixed"
    for width in (1280, 375):
        page.set_viewport_size({"width": width, "height": 820})
        page.wait_for_function("document.documentElement.scrollWidth<=window.innerWidth")
        assert page.get_by_role("img", name="Mixed outcome share", exact=False).count() == 1
    button("Inspect 0 meV window").click()
    page.get_by_label("Elements in formula").select_option(label="5+")
    page.get_by_label("Screening rule").select_option(value="2")
    zero = download()
    assert zero["window"] == 0 and zero["elements"] == "5+" and zero["rule"]["gapMin"] == 3
    page.get_by_label("Energy above minimum").select_option(value="6")
    button("All pass (2+)").click()
    page.get_by_label("Elements in formula").select_option(value="-1")
    page.get_by_label("Example composition").select_option(index=1)
    page.locator(".sp-work summary").click()
    page.get_by_role("region", name="Outcome transitions", exact=True).wait_for()
    changed = download()
    assert changed["window"] == 100 and changed["settings"]["kind"] == "agree"
    assert all(r["result"] == "Pass" for r in changed["example"] if r["inside"])
    assert not errors, errors
    print("Verified phase screen, mobile layout, transitions and three downloads")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("browser", type=Path)
    parser.add_argument("html", type=Path)
    args = parser.parse_args()
    with sync_playwright() as tool:
        browser = tool.chromium.launch(
            executable_path=str(args.browser.resolve()),
            args=["--disable-gpu", "--disable-dev-shm-usage", "--renderer-process-limit=1"],
        )
        try:
            exercise(browser.new_page(), args.html.resolve().as_uri())
        finally:
            browser.close()
