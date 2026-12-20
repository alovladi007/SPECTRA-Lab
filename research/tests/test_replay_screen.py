"""Check the independent Python verifier against the released paired data."""

from copy import deepcopy
import json
import unittest

from research.replay_screen import ATLAS, PAIRS, UNITS, replay


def example():
    links = json.loads((ATLAS / "links.json").read_bytes())
    geometry = json.loads((ATLAS / "geometry.json").read_bytes())
    row = next(item for item in links if item["jid"] == "JVASP-1996")
    stages = [
        ("geometry", "Geometry", len(links)),
        ("query", "Formula or ID", 1),
        ("element", "Element", 1),
        ("space_group", "Space group", 1),
        ("gap", "All three band gaps", 1),
        ("hull", "Both hull energies", 1),
        ("direct", "Direct gap margin", 1),
    ]
    return {
        "source": PAIRS,
        "units": UNITS,
        "manifest": json.loads((ATLAS / "population.json").read_bytes())["manifest_sha256"],
        "geometryFilter": "all",
        "query": row["id"].lower(),
        "scope": "cohort",
        "offset": 0,
        "limit": None,
        "page": None,
        "more": False,
        "filters": dict(
            element="Na", space_group=225, gap_min=0, gap_max=10, max_hull=0.05, direct_margin=0
        ),
        "rows": [row | geometry[row["id"]]],
        "audit": dict(
            version=1,
            total=len(links),
            matches=1,
            compositions=1,
            stages=[
                dict(
                    key=k, label=label, remaining=n, excluded=len(links) - 1 if k == "query" else 0
                )
                for k, label, n in stages
            ],
            ordering="Ascending three-gap spread, then original link order",
            directToleranceEV=1e-10,
        ),
    }


class ScreenReplay(unittest.TestCase):
    def test_cohort_and_page(self):
        data = example()
        self.assertEqual(replay(data), 1)
        self.assertEqual(replay(data | dict(scope="page", page=0, limit=30)), 1)
        with self.assertRaisesRegex(ValueError, "No such"):
            replay(data | dict(scope="page", page=1, limit=30, offset=30))

    def test_changed_records_and_counts(self):
        data = example()
        for field, value in (("hull", False), ("id", "other"), ("gap", 1), ("ordinal", 0)):
            report = deepcopy(data)
            report["rows"][0][field] = value
            with self.assertRaisesRegex(ValueError, "Record or ordering"):
                replay(report)
        for invalid in (
            {"manifest": "bad"},
            {"query": "si"},
            {"rows": []},
            {"more": True},
            {"audit": data["audit"] | {"matches": True}},
            {"filters": data["filters"] | {"element": "N"}},
        ):
            with self.assertRaises(ValueError):
                replay(data | invalid)
