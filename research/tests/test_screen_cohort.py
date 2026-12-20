"""Exercise streamed page expansion on a small in-memory set of projection rows."""

import csv
from hashlib import sha256
from io import BytesIO, StringIO
import unittest

from research.screen_cohort import FIELDS, summarize

SOURCES = [dict(file="x", sha256="a" * 64, rows=3), dict(file="y", sha256="b" * 64, rows=1)]


def record(i):
    shard = int(i == 3)
    return dict(
        id=f"agm{i}",
        formula="NaCl" if i < 2 else "Si",
        composition="Cl1Na1" if i < 2 else "Si1",
        system="Cl-Na" if i < 2 else "Si",
        sg=225,
        gap=1.0,
        direct=1.05,
        hull=0.0,
        formation=None if i == 3 else -0.037,
        shard=shard,
        ordinal=i if not shard else 0,
        file=SOURCES[shard]["file"],
        sha256=SOURCES[shard]["sha256"],
    )


class CohortStream(unittest.TestCase):
    def setUp(self):
        self.rows = [record(i) for i in range(4)]
        self.page = dict(rows=self.rows[1:3], offset=1, more=True)

    def test_boundaries_and_hash(self):
        out = BytesIO()
        summary = summarize(iter(self.rows), SOURCES, self.page, out)
        self.assertEqual(summary["sha256"], sha256(out.getvalue()).hexdigest())
        self.assertEqual(summary["bytes"], len(out.getvalue()))
        self.assertEqual(summary["calculations"], 4)
        self.assertEqual(summary["compositions"], 2)
        self.assertEqual(summary["by_shard"], [3, 1])
        self.assertEqual(summary["missing_formation"], 1)
        csv_rows = list(csv.DictReader(StringIO(out.getvalue().decode())))
        self.assertEqual(tuple(csv_rows[0]), FIELDS)
        self.assertEqual(csv_rows[-1]["formation"], "")
        self.assertEqual([r["id"] for r in csv_rows], [r["id"] for r in self.rows])
        for start in range(4):
            page = dict(rows=self.rows[start:], offset=start, more=False)
            self.assertEqual(summarize(self.rows, SOURCES, page, None), summary)

    def test_invalid_pages(self):
        for patch in [dict(rows=self.rows[:2]), dict(more=False), dict(offset=3)]:
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                summarize(self.rows, SOURCES, self.page | patch, None)

    def test_outside_page(self):
        for patch in [
            dict(ordinal=1),
            dict(ordinal=False),
            dict(file="bad"),
            dict(sha256="bad"),
            dict(shard=-1),
            dict(shard=True),
            dict(unexpected=123),
        ]:
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                summarize(self.rows[:-1] + [self.rows[-1] | patch], SOURCES, self.page, None)
