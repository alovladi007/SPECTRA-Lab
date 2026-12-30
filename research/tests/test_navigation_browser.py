"""Exercise the Studio area selector, horizontal rail and non-sensitive URLs."""

import argparse
from pathlib import Path

from playwright.sync_api import expect, sync_playwright


def check(page, url):
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.set_default_timeout(60000)
    page.goto(url + "#area=materials-search")
    page.get_by_role("heading", name="Materials search", exact=True).wait_for()
    menu = page.locator(".sp-jump select")
    nav = page.get_by_role("navigation", name="Research areas")
    groups = menu.locator("optgroup")
    assert groups.count() == 4
    names = menu.locator("option").all_text_contents()
    buttons = nav.get_by_role("button")
    assert len(names) == len(set(names)) == buttons.count()
    assert set(buttons.all_text_contents()) == set(names)

    def visible_active(name):
        expect(nav.locator('[aria-pressed="true"]')).to_have_text(name)
        expect(menu.locator("option:checked")).to_have_text(name)
        page.wait_for_function("""() => {
            const nav = document.querySelector('.sp-tabs')
            const a = nav.querySelector('[aria-pressed=true]').getBoundingClientRect()
            const b = nav.getBoundingClientRect()
            return a.left >= b.left - 2 && a.right <= b.right + 2
        }""")
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1")

    visible_active("Materials search")
    menu.select_option(label="Knowledge graph")
    page.get_by_role("heading", name="Knowledge graph", exact=True).wait_for()
    visible_active("Knowledge graph")
    assert page.url.endswith("#area=knowledge-graph")
    page.go_back()
    visible_active("Materials search")
    page.go_forward()
    visible_active("Knowledge graph")
    page.reload()
    visible_active("Knowledge graph")

    for width in (390, 320, 800, 1440):
        page.set_viewport_size({"width": width, "height": 840})
        menu.select_option(label="Film design")
        visible_active("Film design")
        advance = page.get_by_role("button", name="Scroll to later research areas")
        expect(advance).to_be_enabled()
        advance.focus()
        advance.press("Enter")
        page.wait_for_function("document.querySelector('.sp-tabs').scrollLeft > 5")
        menu.select_option(label="STEM microscopy")
        page.get_by_role("heading", name="STEM microscopy", exact=True).wait_for()
        visible_active("STEM microscopy")
        expect(advance).to_be_disabled()
        prev = page.get_by_role("button", name="Scroll to earlier research areas")
        expect(prev).to_be_enabled()
        prev.click()
        page.wait_for_function("""() => {
          const nav = document.querySelector('.sp-tabs')
          return nav.scrollLeft + nav.clientWidth < nav.scrollWidth - 3
        }""")
    assert not errors, errors
    print(f"Verified {len(names)} unique areas, keyboard scroll and history at four widths")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("browser", type=Path)
    parser.add_argument("preview", type=Path)
    args = parser.parse_args()
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=str(args.browser.resolve()))
        try:
            check(browser.new_page(reduced_motion="reduce"), args.preview.resolve().as_uri())
        finally:
            browser.close()
