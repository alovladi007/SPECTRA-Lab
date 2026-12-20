"""Decimal regression for a reported 50 meV direct-minus-fundamental gap."""

from contextlib import closing
import sqlite3
import unittest

from research.tests.check_crystal_release import exact_window


class DirectWindow(unittest.TestCase):
    def test_inclusive_decimal_rule(self):
        with closing(sqlite3.connect(":memory:")) as db:
            db.execute("CREATE TABLE material(id TEXT,gap REAL,direct REAL,sg INTEGER,hull REAL)")
            db.executemany(
                "INSERT INTO material VALUES (?,?,?,1,?)",
                [
                    ("agm011751694", 1.2196, 1.2696, 0.0077671227),
                    ("floor", 0.5, 0.5, 0),
                    ("ceiling", 3, 3, 0.05),
                    ("outside", 1.2196, 1.2697, 0.01),
                    ("negative margin", 1.25, 1.24, 0.01),
                    ("unknown", 1.25, None, 0.01),
                    ("negative hull", 1, 1, -1e-9),
                    ("above hull", 1, 1, 0.0501),
                    ("small gap", 0.49, 0.49, 0),
                    ("large gap", 3.01, 3.01, 0),
                ],
            )
            self.assertEqual(exact_window(db), (3, 2, 1, [("agm011751694", 1.2196, 1)]))
