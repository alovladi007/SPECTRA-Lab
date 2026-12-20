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

    def test_studio_grid_and_metadata(self):
        data = example()
        for change in (
            {"filters": data["filters"] | {"gap_min": 0.001}},
            {"filters": data["filters"] | {"max_hull": 0.0501}},
            {"filters": data["filters"] | {"direct_margin": 0.004}},
            {"credit": "unverified", "provenance": "new source"},
            {"provenance": "unknown"},
            {"source_revision": "unknown"},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                replay(data | change)
        from research.replay_screen import STUDIO_CREDIT

        provenance = "Bundled Alexandria manifest SHA-256. Shard and ordinal start at zero."
        with_labels = data | dict(credit=STUDIO_CREDIT, provenance=provenance)
        self.assertEqual(replay(with_labels), 1)
        with self.assertRaisesRegex(ValueError, "provenance"):
            replay(with_labels | dict(provenance="Other release"))
        for query in ("a" * 4097, "🧪" * 2049):
            with self.assertRaisesRegex(ValueError, "search term"):
                replay(data | dict(query=query))

    def test_ambiguous_files(self):
        from research.replay_screen import read_json

        for raw in (
            b'{"source":"A","source":"B"}',
            b'{"rows":[{"gap":1,"gap":2}]}',
            b'{"gap":1e999}',
            b'{"gap":NaN}',
            b'{"gap":Infinity}',
            b'{"filters":{"gap_min":0,"gap_\\u006din":1}}',
        ):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                read_json(raw)
        self.assertEqual(read_json(b'{"gap":1.5}'), {"gap": 1.5})
