"""Reconcile the date replay to UCI lines and every archived refit without sklearn."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import gzip
import json
from pathlib import Path
from zipfile import ZipFile

from research.alexandria import digest
from research.sources import ATLAS, SOURCES, verified

ROOT = Path(__file__).resolve().parent / "secom"
REPORT = ATLAS / "secom_stability.json"
RAW = ROOT / "daily-ranks.bin.gz"
METHODS = ["trees", "linear", "missing"]


def calendar():
    with ZipFile(verified(ROOT, "secom")) as z:
        lines = z.read("secom_labels.data").decode().splitlines()
        if sum(1 for _ in z.open("secom.data")) != len(lines):
            raise ValueError("Mismatched UCI rows")
    by_id = {}
    dates = {}
    for i, line in enumerate(lines, 1):
        day = datetime.strptime(line.split('"')[1], "%d/%m/%Y %H:%M:%S").date().isoformat()
        by_id[i] = (day, int(line.split()[0]) == 1)
        dates.setdefault(day, []).append(i)
    return by_id, dates


def replay(study, report, raw):
    labels, dates = calendar()
    draws = report["draws"]
    if (
        report["methods"] != METHODS
        or study["source"] != list(SOURCES["secom"])
        or report["source"] != study["source"][1]
        or report["study"] != digest(ATLAS / "secom.json")
        or report["model_code"] != digest(ROOT.parent / "yield_study.py")
        or report["refit_code"] != digest(ROOT.parent / "secom_stability.py")
        or len(study["folds"]) != 4
        or draws != 512
    ):
        raise ValueError("SECOM provenance mismatch")
    observed = []
    offset = 0
    # Fractional carry can make an individual day’s capacity nonmonotone.
    # Recompute it explicitly at each integer budget.
    totals = [[[0] * draws for _ in range(101)] for _ in METHODS]
    for window, fold in zip(report["windows"], study["folds"], strict=True):
        if (
            window[0]["date"] != fold["start"]
            or window[-1]["date"] != fold["end"]
            or fold["train_end"] >= fold["start"]
        ):
            raise ValueError("Invalid training cutoff")
        earlier = [v for v in labels.values() if v[0] < fold["start"]]
        if (
            len(earlier) != fold["train"]
            or sum(y for _, y in earlier) != fold["train_fail"]
            or max(d for d, _ in earlier) != fold["train_end"]
        ):
            raise ValueError("Training counts differ from source")
        ids = [i for day in window for i in day["ids"]]
        if len(ids) != fold["n"] or sum(labels[i][1] for i in ids) != fold["fail"]:
            raise ValueError("Window counts differ from source")
        for method in METHODS:
            rows = fold["ranked"][method]
            if sorted(i for i, _, _ in rows) != sorted(ids) or any(
                labels[i][1] != y or not 0 <= s <= 1 for i, y, s in rows
            ):
                raise ValueError("Forward scores disagree with labels")
        before = 0
        for day in window:
            date = day["date"]
            observed.append(date)
            if sorted(day["ids"]) != dates[date]:
                raise ValueError("Incorrect production day")
            n = len(day["ids"])
            slots = [((before + n) * p) // 100 - (before * p) // 100 for p in range(101)]
            before += n
            for m, hist in enumerate(day["hist"]):
                block = raw[offset : offset + n * draws]
                offset += n * draws
                if len(block) != n * draws or len(hist) != n or m >= len(METHODS):
                    raise ValueError("Truncated daily replay")
                if any(
                    sorted(block[j : j + n]) != list(range(1, n + 1))
                    for j in range(0, len(block), n)
                ):
                    raise ValueError("Rank permutation invalid")
                for k, i in enumerate(day["ids"]):
                    ranks = block[k::n]
                    counts = Counter(ranks)
                    if hist[k] != [counts[j] for j in range(1, n + 1)]:
                        raise ValueError("Selection frequencies disagree with archived refits")
                    if labels[i][1]:
                        for p, cap in enumerate(slots):
                            if cap:
                                line = totals[m][p]
                                for j, rank in enumerate(ranks):
                                    line[j] += int(rank <= cap)
            if len(day["hist"]) != len(METHODS):
                raise ValueError("Missing method")
    if offset != len(raw) or observed != sorted(dates)[35:] or len(observed) != 51:
        raise ValueError("Incomplete forward replay")
    return [
        [[a[int((draws - 1) * q)] for q in (0.025, 0.5, 0.975)] for a in map(sorted, method)]
        for method in totals
    ]


def check_daily():
    report = json.loads(REPORT.read_bytes())
    study = json.loads((ATLAS / "secom.json").read_bytes())
    if (
        digest(RAW) != report["ranks_sha256"]
        or replay(study, report, gzip.decompress(RAW.read_bytes())) != report["hit_range"]
    ):
        raise ValueError("Daily sensitivity release mismatch")


def pack(cache):
    import numpy as np
    from research.secom_stability import build

    report = build(ROOT, cache)
    study = json.loads((ATLAS / "secom.json").read_bytes())
    raw = bytearray()
    for i, window in enumerate(report["windows"]):
        with np.load(cache / f"window-{i}.npz", allow_pickle=False) as f:
            pos = {int(k): j for j, k in enumerate(f["ids"])}
            ranks = f["ranks"]
        for day in window:
            idx = [pos[k] for k in day["ids"]]
            raw.extend(ranks[:, :, idx].transpose(1, 0, 2).tobytes())
    report["hit_range"] = replay(study, report, raw)
    RAW.write_bytes(gzip.compress(bytes(raw), compresslevel=9, mtime=0))
    report["ranks_sha256"] = digest(RAW)
    REPORT.write_text(json.dumps(report, allow_nan=False, separators=(",", ":")) + "\n")
    check_daily()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    pack(parser.parse_args().cache)
