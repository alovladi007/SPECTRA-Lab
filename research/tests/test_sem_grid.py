"""Quick algebra and coverage checks for the extended SEM sensitivity experiment."""

import csv
from io import StringIO
import unittest

from research.check_sem_grid import ARCHIVE, encode, summary, verify


def setting(percent, trim, score):
    return dict(
        dose=50,
        bright=True,
        percent=percent,
        block=4,
        trim=trim,
        measured=None if score is None else dict(withheld=score, tail=None),
        width=100.0,
        nominalWidth=105.0,
    )


class Grid(unittest.TestCase):
    def test_ambiguous_line(self):
        with self.assertRaisesRegex(ValueError, "Duplicate JSON field"):
            next(verify(iter(['{"dose":80,"dose":50}'])))

    def test_incomplete_pairs(self):
        inputs = [
            setting(35, 0, -0.2),
            setting(50, 0, 0.1),
            setting(65, 0, None),
            setting(35, 16, 0.2),
            setting(50, 16, 0.0),
            setting(65, 16, 0.5),
        ]
        full, trim = summary(inputs)
        self.assertEqual((full["valid"], full["positive"]), (2, 1))
        self.assertEqual((trim["valid"], trim["positive"]), (3, 2))
        self.assertEqual((trim["paired"], trim["gained"], trim["lost"]), (2, 1, 1))
        self.assertAlmostEqual(trim["median_change_pp"], 15.0)
        self.assertEqual(trim["complete_tracking"], 0)
        with self.assertRaises(ValueError):
            summary(inputs[:-1])
        with self.assertRaises(ValueError):
            summary(inputs + [inputs[0]])
        self.assertEqual(len(list(csv.DictReader(StringIO(encode([full, trim]).decode())))), 2)

    def test_archive(self):
        with ARCHIVE.open(encoding="ascii", newline="") as f:
            rows = list(csv.DictReader(f))
        index = {(int(r["dose_mJ_cm2"]), r["contrast"], int(r["trim_px"])): r for r in rows}
        self.assertEqual(len(rows), 40)
        self.assertEqual(len(index), 40)
        self.assertEqual(sum(int(r["settings"]) for r in rows), 4960)
        for (dose, contrast, trim), r in index.items():
            with self.subTest(dose=dose, contrast=contrast, trim=trim):
                full = index[dose, contrast, 0]
                for col in ("settings", "paired", "valid", "complete_tracking"):
                    self.assertEqual(int(r[col]), 124)
                self.assertEqual(
                    int(r["positive"]) - int(full["positive"]), int(r["gained"]) - int(r["lost"])
                )
                self.assertLessEqual(
                    float(r["min_reduction_pct"]), float(r["median_reduction_pct"])
                )
                self.assertLessEqual(
                    float(r["median_reduction_pct"]), float(r["max_reduction_pct"])
                )
                for k in ("min_width_nm", "max_width_nm", "min_nominal_nm", "max_nominal_nm"):
                    self.assertEqual(r[k], full[k])
        self.assertEqual(int(index[50, "bright", 40]["gained"]), 124)
        self.assertEqual(int(index[70, "dark", 128]["lost"]), 110)
