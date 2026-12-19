"""Query Crossref conservatively. Retain bibliographic fields only, no abstracts."""

import argparse
import html
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from research.alexandria import digest
from research.sources import ATLAS

SEARCHES = {
    "Lithography": [
        "EUV lithography",
        "lithography overlay metrology",
        "photoresist line edge roughness",
        "computational lithography",
        "optical proximity correction",
        "nanoimprint lithography",
    ],
    "Metrology": [
        "spectroscopic ellipsometry thin films",
        "critical dimension metrology",
        "semiconductor scatterometry",
        "wafer inspection",
        "semiconductor defect detection",
        "wafer thickness metrology",
    ],
    "Manufacturing": [
        "semiconductor manufacturing yield",
        "semiconductor virtual metrology",
        "semiconductor fault detection",
        "wafer map defect",
        "chemical mechanical polishing",
        "semiconductor run to run control",
    ],
    "Process": [
        "atomic layer deposition",
        "plasma etching",
        "selective epitaxy",
        "ion implantation silicon",
        "silicon carbide epitaxy",
        "chemical vapor deposition",
    ],
    "Power devices": [
        "SiC MOSFET",
        "gallium nitride HEMT",
        "gallium oxide transistor",
        "diamond power semiconductor",
        "Schottky barrier diode",
        "GaN power device",
    ],
    "Logic and memory": [
        "FinFET",
        "gate all around transistor",
        "nanosheet transistor",
        "resistive switching memory",
        "ferroelectric memory",
        "spin transfer torque memory",
    ],
    "Photonics": [
        "silicon photonics",
        "silicon nitride waveguide",
        "germanium photodetector",
        "semiconductor laser",
        "quantum dot photodetector",
        "antireflection coating silicon",
    ],
    "Materials": [
        "two dimensional semiconductor",
        "van der Waals heterostructure",
        "transition metal dichalcogenide",
        "semiconductor band gap prediction",
        "selenide crystal semiconductor",
        "quaternary chalcogenides",
    ],
    "Integration": [
        "hybrid bonding wafer",
        "chiplet interconnect",
        "through silicon via",
        "semiconductor packaging thermal",
        "three dimensional integrated circuit",
        "semiconductor thermal interface",
    ],
    "Reliability": [
        "bias temperature instability",
        "time dependent dielectric breakdown",
        "hot carrier degradation",
        "interconnect electromigration",
        "MOSFET reliability",
        "semiconductor radiation effects",
    ],
    "Simulation": [
        "semiconductor TCAD",
        "semiconductor device simulation",
        "density functional semiconductor band gap",
        "semiconductor compact model",
        "semiconductor Monte Carlo transport",
        "machine learning interatomic potential",
    ],
    "Design automation": [
        "electronic design automation",
        "VLSI placement routing",
        "CMOS analog circuit design",
        "static timing analysis",
        "semiconductor design for manufacturability",
        "VLSI power optimization",
    ],
}
END = "https://api.crossref.org/works?"
STOP = {"to", "the", "a", "of", "for", "in", "on", "and", "an", "by", "at", "with"}
FORM = {"three": "3", "two": "2", "dimensional": "d", "gallium": "gallium"}


def tokens(text):
    return {
        FORM.get(w, w.rstrip("s") if len(w) > 4 else w)
        for w in re.findall(r"[a-z]+|\d+", text.lower())
        if w not in STOP
    }


def clean(s):
    return " ".join(html.unescape(re.sub(r"<[^>]+>", "", s)).split())


def url(term, size):
    return END + urllib.parse.urlencode(
        {
            "query.title": term,
            "rows": size,
            "filter": "from-pub-date:1990-01-01,until-pub-date:2026-12-18",
            "select": "DOI,title,published,container-title,is-referenced-by-count,type",
        }
    )


def fetch(root, term, size):
    request = url(term, size)
    cache = root / f"{term.replace(' ','_')}-{size}.json"
    if not cache.is_file():
        for attempt in range(4):
            try:
                time.sleep(1.5)
                req = urllib.request.Request(
                    request,
                    headers={
                        "User-Agent": "SPECTRA-research/1.0 (https://github.com/alovladi007/SPECTRA-Lab)"
                    },
                )
                with urllib.request.urlopen(req, timeout=90) as r:
                    raw = r.read()
                if json.loads(raw)["status"] != "ok":
                    raise ValueError("Unexpected response")
                cache.write_bytes(raw)
                break
            except (OSError, ValueError) as e:
                print(term, type(e).__name__, str(e)[:130], flush=True)
                if isinstance(e, urllib.error.HTTPError) and e.code in (400, 403, 404):
                    raise
                if attempt == 3:
                    raise
                time.sleep(15 * (2**attempt))
    return json.loads(cache.read_bytes())["message"]["items"], dict(
        query=term, url=request, sha256=digest(cache)
    )


def row(item, term):
    if item["type"] not in {"journal-article", "proceedings-article"}:
        return
    title = clean((item.get("title") or [""])[0])
    venue = clean((item.get("container-title") or [""])[0])
    doi = item["DOI"].lower()
    date = item.get("published", {}).get("date-parts", [[]])[0]
    if not date or not 1990 <= date[0] <= 2026 or not title or not venue or len(title) > 350:
        return
    if not re.fullmatch(r"10\.\d{4,9}/\S+", doi) or re.search(
        r"^(correction|erratu|retract|withdraw|editorial|preface)", title.lower()
    ):
        return
    want = tokens(term)
    have = tokens(title)
    if len(want & have) < max(1, len(want) - int(len(want) >= 4)):
        return
    return [doi, title, date[0], venue, item.get("is-referenced-by-count", 0)]


def collect(root, size):
    root.mkdir(parents=True, exist_ok=True)
    works = {}
    manifest = []
    for section, queries in SEARCHES.items():
        for term in queries:
            items, meta = fetch(root, term, size)
            count = 0
            for item in items:
                record = row(item, term)
                if record is None:
                    continue
                saved = works.setdefault(record[0], record + [[]])
                if section not in saved[-1]:
                    saved[-1].append(section)
                count += 1
            manifest.append({**meta, "section": section, "kept": count})
            print(term, count, len(works), flush=True)
    (ATLAS / "publications.json").write_text(
        json.dumps(
            dict(sections=list(SEARCHES), records=sorted(works.values())),
            ensure_ascii=False,
            separators=(",", ":"),
        )
        + "\n"
    )
    (Path(__file__).with_name("crossref.json")).write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--size", type=int, default=500, choices=range(1, 1001), metavar="1-1000")
    args = p.parse_args()
    collect(args.root, args.size)
