"""Independent SQL checks, including missing energy and direct-gap values."""

from contextlib import closing
import sqlite3
import unittest

from research.replay_phase_risk import QUERY
from research.phase_risk import build, WINDOWS, SCREENS


class PhaseSQL(unittest.TestCase):
    def test_sql_membership(self):
        with closing(sqlite3.connect(":memory:")) as db:
            db.execute(
                "CREATE TABLE material(composition,system,id,sg,formation,gap,direct,hull,shard,ordinal)"
            )
            db.execute("CREATE INDEX family ON material(composition,sg)")
            pairs = [
                ("C1", "C", 0, 1, 1),
                ("C1", "C", 0, 0, 0),
                ("Ga1N1", "Ga-N", 0, 1.2196, 1.2696),
                ("Ga1N1", "Ga-N", 0.05, 1.3, 1.3),
                ("Ga1N1", "Ga-N", 0.051, 0, 0),
                ("In1P1", "In-P", 0, 1, 1),
                ("In1P1", "In-P", None, 2, 2),
                ("H1O1", "H-O", 0, 1, 1),
                ("H1O1", "H-O", 0, 1, None),
                ("B1N1", "B-N", -1, 0, 0),
                ("B1N1", "B-N", -0.999, 0, 0),
                ("B1N1", "B-N", -0.98, 0, 0),
                ("B1N1", "B-N", -0.7, 0, 0),
            ]
            for i, (key, system, e, g, d) in enumerate(pairs):
                db.execute(
                    "INSERT INTO material VALUES(?,?,?,?,?,?,?,?,?,?)",
                    (key, system, str(i), 2, e, g, d, 0, 0, i),
                )
            data = build(db)
            for s, (_, lo, hi, ceiling, margin) in enumerate(SCREENS):
                for w, window in enumerate(WINDOWS):
                    for b in [-1, 0, 1]:
                        cells = [
                            group[w] for j, group in enumerate(data["cells"][s]) if b in (-1, j)
                        ]
                        for kind in ["agree", "mixed"]:
                            values = dict(
                                elements=b,
                                lo=lo,
                                hi=hi,
                                margin=margin,
                                ceiling=ceiling,
                                window=window,
                                kind=kind,
                            )
                            keys = {r[0] for r in db.execute(QUERY, values)}
                            self.assertEqual(
                                keys, {k for cell in cells for k in cell["examples"][kind]}
                            )
            self.assertEqual(data["cells"][0][1][4]["rows"], 7)
