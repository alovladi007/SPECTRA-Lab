"""Validate a real second page, complete CSV, release statistics and corruption handling."""

import csv
import json
from unittest import TestCase

from research.replay_screen import MOUNTED, UNITS
from research.screen_cohort import run
from research.screen_sensitivity import run as analyze

EXPECTED = "663a5e2a7e58d07d2f303338c55610814660a6adaab34ca3b3c8ce8a72d7b2b6"


def check(client, root, database, work):
    from research.tests.check_screen_parity import BASE

    filters = BASE | dict(max_hull=0.05)
    response = client.post(root + "/screen", json=filters | dict(offset=30, limit=30))
    response.raise_for_status()
    result = response.json()
    page = work / "second.json"
    data = dict(
        source=MOUNTED,
        units=UNITS,
        scope="page",
        page=1,
        offset=30,
        limit=30,
        filters=filters,
        geometryFilter=None,
        query="",
        more=result["more"],
        rows=result["rows"],
    )
    page.write_text(json.dumps(data), encoding="utf-8")
    analysis = analyze(page, database)["sensitivity"]
    assert analysis["baseline"] == dict(calculations=115590, compositions=92208)
    assert analysis["always"] == dict(calculations=103139, compositions=82562)
    assert analysis["any"] == dict(calculations=127956, compositions=101720)
    assert [(c["calculations"], c["compositions"]) for c in analysis["changes"]] == [
        (117748, 93967),
        (113518, 90527),
        (113396, 90548),
        (117774, 93867),
        (112170, 89714),
        (118691, 94437),
        (110278, 87996),
        (120513, 96122),
    ]
    print("Reproduced all eight one-step variations and their intersection and union")
    out = work / "full"
    report = run(page, database, out)
    assert report["sha256"] == EXPECTED
    assert (report["calculations"], report["compositions"]) == (115590, 92208)
    assert report["missing_formation"] == 1 and report["bytes"] == 21329467
    assert len(report["by_shard"]) == 58 and min(report["by_shard"]) > 0
    assert sum(report["by_shard"]) == report["calculations"]
    assert report["anchor_offset"] == 30
    file = out / "calculations.csv"
    sample = []
    with file.open(encoding="utf-8", newline="") as stream:
        previous = None
        missing = 0
        for i, r in enumerate(csv.DictReader(stream)):
            key = tuple(float(r[k]) for k in ("gap", "hull", "direct"))
            assert previous is None or previous <= key
            previous = key
            if 30 <= i < 60:
                sample.append(r["id"])
            missing += int(not r["formation"])
        assert i + 1 == report["calculations"] and missing == report["missing_formation"]
    assert sample == [r["id"] for r in result["rows"]]
    assert run(page, database, out, verify=True) == report
    test = TestCase()
    with test.assertRaises(FileExistsError):
        run(page, database, out)
    # Corrupt a byte far beyond the supplied page while keeping the file length.
    with file.open("r+b") as stream:
        stream.seek(-3, 2)
        stream.write(b"x")
    with test.assertRaisesRegex(ValueError, "CSV bytes"):
        run(page, database, out, verify=True)
    print("Replayed the 115,590-row authenticated screen and rejected a modified CSV")
