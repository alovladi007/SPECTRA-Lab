#!/usr/bin/env python3
"""Static a11y sweep — Session 7.3 (also doubles as a regression guard).

Greps the apps/web/src tree for the canonical jsx-a11y violations the
build-plan acceptance asks about:

  - <img> without alt
  - <input> with no associated label / aria-label / id
  - <div onClick> with no role+tabIndex
  - <button> with no visible text content AND no aria-label

This catches the static-detectable cases. Findings are best-effort —
reconcile with the file by eye before fixing or filing. The runtime
@axe-core/react audit at apps/web/src/lib/a11y.ts catches the dynamic
cases (color contrast, ARIA wiring across portals, etc.) that a grep
can't.

Usage:
    python3 scripts/a11y_sweep.py                # scan everything
    python3 scripts/a11y_sweep.py app/dashboard  # scan a subpath

Exit code: 0 if clean, 1 if findings.
"""

from __future__ import annotations

import re
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
WEB_SRC = REPO_ROOT / "apps" / "web" / "src"

LABEL_HINT = re.compile(r"<[lL]abel\b")


def file_has_label_keyword(text: str) -> bool:
    return bool(LABEL_HINT.search(text)) or "aria-label" in text or "aria-labelledby" in text


def scan_file(path: Path) -> list[tuple[str, str]]:
    text = path.read_text(errors="ignore")
    findings: list[tuple[str, str]] = []
    has_label = file_has_label_keyword(text)

    for m in re.finditer(r"<img\b[^>]*>", text):
        if "alt=" not in m.group():
            findings.append(("img without alt", m.group()[:90].replace("\n", " ")))

    for m in re.finditer(r"<input\b[^>]*>", text):
        tag = m.group()
        if 'type="hidden"' in tag or "type='hidden'" in tag:
            continue
        if "aria-label" in tag or "aria-labelledby" in tag or "id=" in tag:
            continue
        if has_label:
            continue
        findings.append(("input without label/aria-label/id", tag[:90].replace("\n", " ")))

    for m in re.finditer(r"<div\b[^>]*onClick=[^>]*>", text):
        tag = m.group()
        if "role=" in tag and "tabIndex=" in tag:
            continue
        findings.append(("div onClick missing role+tabIndex", tag[:90].replace("\n", " ")))

    for m in re.finditer(r"<button\b([^>]*)>([\s\S]*?)</button>", text):
        attrs, inner = m.group(1), m.group(2)
        if "aria-label=" in attrs or "aria-labelledby=" in attrs:
            continue
        body = re.sub(r"\{/\*[\s\S]*?\*/\}", "", inner).strip()
        stripped = re.sub(r"\{[^}{]*\}", "", body)
        stripped = re.sub(r"<[^>]+>", "", stripped).strip()
        if stripped:
            continue
        # Look for quoted text inside JSX expressions (e.g. ternary labels).
        if re.search(r"['\"]([^'\"]{2,})['\"]", body):
            continue
        findings.append(
            ("button with no visible text or aria-label", m.group()[:90].replace("\n", " "))
        )

    return findings


def main(argv: list[str]) -> int:
    subpath = argv[1] if len(argv) > 1 else None
    root = (WEB_SRC / subpath) if subpath else WEB_SRC
    if not root.exists():
        print(f"path not found: {root}", file=sys.stderr)
        return 2

    files = sorted(root.rglob("*.tsx"))
    grouped: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for f in files:
        if "node_modules" in f.parts:
            continue
        for kind, snippet in scan_file(f):
            rel = str(f.relative_to(REPO_ROOT))
            grouped[rel].append((kind, snippet))

    if not grouped:
        print("a11y sweep: clean")
        return 0

    total = 0
    for rel in sorted(grouped):
        print(f"\n--- {rel} ---")
        for kind, snip in grouped[rel]:
            total += 1
            print(f"  [{kind}] {snip}")

    print(f"\nTOTAL: {total} finding(s) across {len(grouped)} file(s)")
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
