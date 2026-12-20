"""Test exact extrema independently by vertex enumeration and TypeScript replay."""

import json
import math
import shutil
import subprocess
import unittest
from itertools import product
from pathlib import Path

from research.phase_bounds import DEFAULT, extrema, load, replay, study


class Bounds(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.groups = load()

    def test_corners(self):
        checked = 0
        for family in self.groups.values():
            if len(family) > 9:
                continue
            for scale in (0, 10):
                lo, _, hi = extrema(family, 25, 5, scale)
                corners = []
                for offsets in product((-5, 5), repeat=len(family) - 1):
                    total = 1
                    bad = 0
                    for (_, e, hit), offset in zip(family[1:], offsets, strict=True):
                        distance = max(0, (e - family[0][1]) * 1000 + offset)
                        if distance <= 25 + 1e-9:
                            value = math.exp(-distance / scale) if scale else 1
                            total += value
                            if not hit:
                                bad += value
                    corners.append(bad / total)
                self.assertAlmostEqual(lo, min(corners), places=12)
                self.assertAlmostEqual(hi, max(corners), places=12)
            checked += 1
        self.assertGreater(checked, 1900)

    def test_primary(self):
        r = study(self.groups, **DEFAULT)
        self.assertEqual(r["atQuarter"], [260, 412, 534])
        self.assertEqual(r["conflicts"], [621, 706, 761])
        with self.assertRaises(ValueError):
            study(self.groups, 50, 1, 10)

    def test_exports(self):
        node = shutil.which("node")
        if not node or tuple(
            map(int, subprocess.check_output([node, "-v"], text=True)[1:].split(".")[:2])
        ) < (22, 18):
            self.skipTest("Requires Node 22.18+")
        seen = set()
        with subprocess.Popen(
            [node, "research/tests/test_phase_bounds.mjs", "--emit"],
            cwd=Path(__file__).resolve().parents[2],
            stdout=subprocess.PIPE,
        ) as child:
            with child.stdout as stream:
                for line in stream:
                    packet = json.loads(line)
                    seen.add(tuple(sorted(packet["settings"].items())))
                    replay(packet, self.groups)
            self.assertEqual(child.wait(), 0)
        self.assertEqual(len(seen), 64)
        packet["result"]["rows"][-1]["shares"][0] += 0.005
        with self.assertRaises(ValueError):
            replay(packet, self.groups)
