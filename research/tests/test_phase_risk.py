"""Small exact counterexamples for the full-index decision audit."""

import sqlite3
import unittest
from contextlib import closing

from research.phase_risk import SCREENS, WINDOWS, build, decision, trajectory


def row(i, energy=0, gap=1, direct=1, hull=0, sg=1, key="Ga1N1"):
    return (key, f"agm{i:09d}", sg, energy, gap, direct, hull, 0, i)


class PhaseRisk(unittest.TestCase):
    def test_decimal_edges(self):
        rule = SCREENS[0]
        self.assertTrue(decision(row(1, gap=1.2196, direct=1.2696, hull=0.05), rule))
        self.assertTrue(decision(row(1, gap=0.5, direct=0.5), rule))
        self.assertTrue(decision(row(1, gap=3, direct=3), rule))
        self.assertFalse(decision(row(1, gap=1.2196, direct=1.2697), rule))
        self.assertFalse(decision(row(1, gap=1, direct=0.99), rule))
        self.assertFalse(decision(row(1, hull=-1e-9), rule))
        self.assertFalse(decision(row(1, hull=0.05001), rule))
        self.assertIsNone(decision(row(1, direct=None), rule))
        self.assertTrue(decision(row(1, direct=None), SCREENS[3]))
        self.assertTrue(decision(row(1, gap=3, direct=None), SCREENS[2]))

    def test_single_agreement_disagreement_unknown(self):
        rows = [row(1, -1), row(2, -0.995, sg=2), row(3, -0.99, gap=0), row(4, -0.975, gap=None)]
        curve = trajectory(rows, SCREENS[0])
        self.assertEqual(curve[:4], [(1, 1, 1, 1), (2, 2, 2, 2), (3, 3, 2, 2), (4, 4, 2, 2)])
        self.assertTrue(all(v[0] == 4 for v in trajectory([row(1), row(2, None)], SCREENS[0])))

    def test_ties_and_no_pass_to_mixed(self):
        self.assertEqual(trajectory([row(1), row(2)], SCREENS[0])[0], (2, 2, 2, 1))
        rows = [row(1, gap=0), row(2, 0.005001)]
        self.assertEqual([v[0] for v in trajectory(rows, SCREENS[0])][:3], [0, 0, 3])

    def test_partitions_and_permutation(self):
        rows = [
            row(1),
            row(2, 0.02, sg=1),
            row(3, 0.025, sg=2),
            row(4, 0.201, gap=0),
            row(5, key="C1"),
            row(6, None, key="H1O1"),
        ]

        def study(records):
            with closing(sqlite3.connect(":memory:")) as db:
                db.execute(
                    "CREATE TABLE material(composition,id,sg,formation,gap,direct,hull,shard,ordinal)"
                )
                db.execute("CREATE INDEX family ON material(composition,sg)")
                db.executemany("INSERT INTO material VALUES(?,?,?,?,?,?,?,?,?)", records)
                return build(db)

        result = study(rows)
        self.assertEqual(study(reversed(rows)), result)
        binary = result["cells"][0][1]
        self.assertEqual(binary[0]["counts"], [0, 1, 0, 0, 1])
        self.assertEqual(binary[3]["counts"], [0, 0, 1, 0, 1])
        self.assertEqual(binary[3]["multiGroup"], 1)
        self.assertEqual(binary[3]["transitions"][7], 1)
        self.assertEqual(len(result["examples"]["Ga1N1"]), 3)
        for groups in result["cells"]:
            for group in groups:
                self.assertEqual(len(group), len(WINDOWS))
                for a, b in zip(group, group[1:], strict=False):
                    for i in range(5):
                        self.assertEqual(sum(b["transitions"][i * 5 : i * 5 + 5]), a["counts"][i])
                        self.assertEqual(sum(b["transitions"][i::5]), b["counts"][i])
