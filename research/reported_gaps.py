"""Literature coverage audit, with one median vote per DOI.

Text-mined values can include theory, alloys, cross references, transcription
errors and repeated claims. No source sentences or publisher text are exported.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import shutil
import statistics
import urllib.request
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from research.alexandria import digest, signature
from research.sources import ATLAS

URL = "https://raw.githubusercontent.com/QingyangDong-qd220/BandgapDatabase1/fc4046aea2d190253dcd32f1a38f469431bbac97/database.zip"
SHA = "61bc781d99a0a33786fdbde5b6317a92dd49b34a431964b7d4a91f98e7a7607c"
PART = re.compile(r"([A-Z][a-z]?)([1-9][0-9]{0,3})?")


def plain(formula, allowed):
    parts = PART.findall(formula)
    if not 2 <= len(parts) <= 12 or "".join(k + n for k, n in parts) != formula:
        return None
    counts = {k: int(n or "1") for k, n in parts}
    if len(counts) != len(parts) or not set(counts) <= allowed:
        return None
    return counts


def collect(root, allowed):
    root.mkdir(exist_ok=True, parents=True)
    path = root / "dong.zip"
    if not path.exists():
        tmp = path.with_suffix(".part")
        with urllib.request.urlopen(URL, timeout=120) as inp, tmp.open("wb") as out:
            shutil.copyfileobj(inp, out)
        if digest(tmp) != SHA:
            raise ValueError("Article database changed")
        tmp.replace(path)
    if digest(path) != SHA:
        raise ValueError("Content hash mismatch")
    entries = defaultdict(lambda: defaultdict(list))
    accepted = 0
    with ZipFile(path) as archive, io.TextIOWrapper(archive.open("database.csv")) as f:
        for n, row in enumerate(csv.DictReader(f), 1):
            if (
                row["BandgapDB"] != "False"
                or row["AutoSentenceParser"] != "True"
                or row["Snowball"] != "True"
            ):
                continue
            doi = row["DOI"].strip().lower()
            if not re.fullmatch(r"10\.\d{4,9}/[-._;()/:a-z0-9]+", doi):
                continue
            counts = plain(row["Name"], allowed)
            if (
                not counts
                or row["Unit"] != "ElectronVolt^(1.0)"
                or not re.fullmatch(r"\[\d+\.?\d*\]", row["Value"])
            ):
                continue
            v = float(row["Value"][1:-1])
            if 0 <= v <= 15:
                entries[signature(counts)][doi].append(v)
                accepted += 1
    return dict(rows=n, accepted=accepted, formulas=len(entries)), entries


def run(root):
    # Parsing a reported formula does not need the transfer model.
    from pymatgen.core import Composition
    from research.transfer import load, infer, summary, uncertainty

    net = json.loads((ATLAS / "ensemble.json").read_bytes())
    elements = net["elements"]
    allowed = {el for el, n in zip(elements, net["element_rows"]) if n}
    info, grouped = collect(root, allowed)
    matbench = {"-".join(sorted(Composition(f).get_el_amt_dict())) for f, _ in load(root)}
    test = []
    catalog = {}
    for key, records in sorted(grouped.items()):
        c = plain(key, allowed)
        system = "-".join(sorted(c))
        papers = sorted((statistics.median(v), k) for k, v in records.items())
        median = statistics.median(v for v, _ in papers)
        disjoint = system not in matbench
        if disjoint and int(hashlib.sha256(system.encode()).hexdigest()[:8], 16) % 10 == 0:
            test.append((system, int(median >= 0.5), len(papers), [c.get(k, 0) for k in elements]))
        if len(papers) >= 2:
            chosen = {0, len(papers) // 2, len(papers) - 1}
            catalog[key] = dict(
                n=len(papers), median=median, examples=[papers[i] for i in sorted(chosen)]
            )
    info.update(repeated=len(catalog), sha256=SHA, source=URL, doi="10.1038/s41597-022-01294-6")
    print(info, flush=True)
    if test:
        systems, y, articles, counts = map(np.array, zip(*test))
        groups = np.nonzero(net["space_group_rows"])[0]
        freq = np.array(net["space_group_rows"])[groups]
        scores = np.mean([infer(w, counts, groups) for w in net["models"]], axis=0)
        other = json.loads((ATLAS / "blind.json").read_bytes())
        no_sym = np.mean([infer(w, counts, np.array([0])) for w in other["models"]], axis=0).ravel()
        for name, mask in [("all", articles >= 1), ("repeated_only", articles >= 2)]:
            labels = y[mask]
            result = dict(
                n=len(labels), positive=int(labels.sum()), systems=len(set(systems[mask]))
            )
            if len(labels) >= 50 and min(labels.sum(), len(labels) - labels.sum()) >= 5:
                for k, v in [
                    ("empirical", scores @ (freq / freq.sum())),
                    ("uniform", scores.mean(1)),
                    ("blind", no_sym),
                ]:
                    result[k] = summary(labels, v[mask], systems[mask])
                result["ci"] = uncertainty(
                    labels,
                    [
                        v[mask]
                        for v in (
                            scores @ (freq / freq.sum()),
                            scores.mean(1),
                            scores.mean(1),
                            no_sym,
                        )
                    ],
                    systems[mask],
                )
                del result["ci"]["minus_electronegativity"]
            info[name] = result
            print(name, result)
    (ATLAS / "reported.json").write_text(
        json.dumps(dict(info=info, catalog=catalog), allow_nan=False, separators=(",", ":")) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
