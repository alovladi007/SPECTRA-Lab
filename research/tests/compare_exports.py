"""Byte-for-byte browser regression across a local build and authenticated Studio."""

from playwright.sync_api import sync_playwright

from research.tests.check_preview import check
from research.tests.smoke_studio import exercise


def capture(executable, url, user=None, session=None):
    records = []
    print("Checking", "authenticated" if session else "portable", "downloads", flush=True)
    with sync_playwright() as tool:
        browser = tool.chromium.launch(executable_path=str(executable.resolve()))
        try:
            exercise(browser, url, user, session, capture=records)
        finally:
            browser.close()
    return records


def portable_exports(executable, preview):
    check(preview, release=True)
    return capture(executable, preview.resolve().as_uri())


def compare_exports(origin, executable, expected, viewer, tokens):
    actual = capture(executable, origin + "/dashboard/research", viewer, tokens)
    if not expected or len(expected) != len(actual):
        raise ValueError(
            f"Download count differs: {len(expected)} portable, {len(actual)} authenticated"
        )
    differences = [
        (i, a[0], b[0]) for i, (a, b) in enumerate(zip(expected, actual, strict=True), 1) if a != b
    ]
    if differences:
        raise ValueError(f"Different Studio downloads at {differences}")
    print(
        f"Matched {len(expected)} shared downloads byte for byte ({sum(row[2] for row in expected):,} bytes)"
    )
