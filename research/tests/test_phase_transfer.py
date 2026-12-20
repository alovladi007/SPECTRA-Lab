"""Boundary, multiplicity, cohort and scoring checks for the frozen transfer study."""

import json
import math
import sqlite3
import unittest
from contextlib import closing

from research.phase_transfer import LIMITS, OUTPUT, collect, mixtures, sql_check
from research.sources import ATLAS


class Transfer(unittest.TestCase):
    def test_sql(self):
        model = json.loads((ATLAS / "phase_triage.json").read_bytes())
        with closing(sqlite3.connect(":memory:")) as db:
            db.execute(
                "CREATE TABLE material(composition,id,sg,formation,gap,direct,hull,shard,ordinal)"
            )
            db.execute("CREATE INDEX family ON material(composition,sg)")
            db.execute("CREATE INDEX screen ON material(gap,hull,direct)")
            for i, (key, energy, gap, direct) in enumerate(
                [
                    ("C1", 0, 1, 1),
                    ("C1", 0, 0, 0),
                    ("Ga1N1", -1, 1, 1.05),
                    ("Ga1N1", -0.975, 1, 1),
                    ("Ga1N1", -0.90, 0, 0),
                    ("Ga1N1", -0.85, 1, None),
                    ("In1P1", 0, 1, 1),
                    ("In1P1", None, 2, 2),
                    ("H1O1", 0, 0, 0),
                    ("H1O1", 0.01, 1, 1),
                ]
            ):
                db.execute(
                    "INSERT INTO material VALUES(?,?,?,?,?,?,?,?,?)",
                    (key, str(i), 2, energy, gap, direct, 0.05, 0, i),
                )
            _, counts, labels = collect(db, model, {2: 0.45})
            self.assertEqual(
                labels, {("Ga1N1", w): ("2", 2 + int(w == 100), 2) for w in [25, 50, 75, 100]}
            )
            self.assertEqual(counts[10]["minimumFails"], 1)
            self.assertEqual(counts[5]["tiedMinimum"], 1)
            sql_check(db, labels)
            with self.assertRaises(ValueError):
                sql_check(db, {})

    def test_weights(self):
        rows = [
            ("C1", "a", 1, 0, 1, 1, 0),
            ("C1", "b", 1, 0.01, 1, 1, 0),
            ("C1", "c", 2, 0.02, 0, 0, 0),
        ]
        equal, groups, s10, s25, s50 = mixtures(rows)
        self.assertAlmostEqual(equal, 1 / 3)
        self.assertAlmostEqual(groups, 0.5)
        self.assertAlmostEqual(s10, 1 / (math.exp(2) + math.exp(1) + 1))
        self.assertTrue(s10 < s25 < s50 < equal)

    def test_archive(self):
        result = json.loads(OUTPUT.read_bytes())
        model = json.loads((ATLAS / "phase_triage.json").read_bytes())
        cells = result["cells"]
        self.assertEqual([c["window"] for c in cells], LIMITS)
        self.assertEqual(len({c["common"]["roster"] for c in cells}), 1)
        self.assertEqual(
            result["checked"],
            sum(
                p["agree"] + p["mixed"] - p.get("minimumFails", 0) - p.get("tiedMinimum", 0)
                for p in (c["population"] for c in cells)
            ),
        )
        for c in cells:
            for group in ("all", "common", "new"):
                r = c[group]
                if not r:
                    self.assertTrue(group == "new" and c["window"] <= 50)
                    continue
                self.assertAlmostEqual(r["spaceGroup"]["brier"] - r["model"]["brier"], r["gain"][0])
                for value, lo, hi in r["mixtures"]:
                    self.assertTrue(0 <= lo <= hi <= 1)
                    self.assertTrue(0 <= value <= r["model"]["positive"] / r["model"]["n"])
        reference = cells[LIMITS.index(50)]["all"]
        for name, metrics in model["metrics"].items():
            for field, value in metrics.items():
                self.assertAlmostEqual(reference[name][field], value, places=11)
        for actual, expected in zip(
            reference["gain"][1:], model["intervals"]["spaceGroup"], strict=True
        ):
            self.assertAlmostEqual(actual, expected, places=11)

    def test_exports(self):
        from research.replay_phase_transfer import UNITS, replay

        data = json.loads(OUTPUT.read_bytes())
        packet = dict(schema="spectra.phase-transfer.v1", study=data, units=UNITS)
        checked = 0
        for c in data["cells"]:
            for cohort in ("all", "common", "new"):
                for i in range(len(data["methods"])):
                    packet["selection"] = dict(window=c["window"], cohort=cohort, method=i)
                    if c[cohort]:
                        self.assertEqual(replay(packet)["n"], c[cohort]["model"]["n"])
                        checked += 1
                    else:
                        with self.assertRaises(ValueError):
                            replay(packet)
        self.assertEqual(checked, 100)
        for invalid in (True, -1, 5):
            packet["selection"]["method"] = invalid
            with self.assertRaises(ValueError):
                replay(packet)
        packet["selection"]["method"] = 0
        data["cells"][0]["common"]["gain"][0] += 0.01
        with self.assertRaises(ValueError):
            replay(packet)
