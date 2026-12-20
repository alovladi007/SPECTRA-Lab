"""Compare all browser cohorts with the independent exhaustive Python reconstruction."""

import json
import shutil
import subprocess
import unittest
from copy import deepcopy
from pathlib import Path

from research.phase_concordance import DEFAULT, read_inputs, replay, select, summary


class Concordance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.groups = read_inputs()

    def test_reversals(self):
        pairs = select(self.groups, **DEFAULT)
        report = summary(pairs)
        self.assertEqual((report["n"], report["systems"]), (251, 242))
        self.assertEqual(report["opt"]["same"], 243)
        self.assertEqual(report["mbj"]["reversed"], 18)
        self.assertEqual(report["uncertainty"]["tail"], 0.0002)
        self.assertLess(report["uncertainty"]["difference"][1], 0)
        self.assertIsNone(summary([])["opt"]["score"])
        self.assertIsNone(summary(pairs[:8])["uncertainty"])

    def test_exports(self):
        node = shutil.which("node")
        if not node or tuple(
            map(int, subprocess.check_output([node, "-v"], text=True)[1:].split(".")[:2])
        ) < (22, 18):
            self.skipTest("Requires Node 22.18 or later")
        seen = set()
        with subprocess.Popen(
            [node, "research/tests/test_phase_concordance.mjs", "--emit"],
            cwd=Path(__file__).resolve().parents[2],
            stdout=subprocess.PIPE,
        ) as child:
            with child.stdout as stream:
                for line in stream:
                    packet = json.loads(line)
                    replay(packet, self.groups)
                    seen.add(tuple(sorted(packet["settings"].items())))
            self.assertEqual(child.wait(), 0)
        self.assertEqual(len(seen), 36)
        for path, value in [
            (("inputs", "geometry"), "foreign"),
            (("pairs", 0, "low", "jid"), "JVASP-fake"),
            (("pairs", 0, "minimum"), False),
            (("summary", "opt", "same"), True),
            (("settings", "window"), False),
            (("summary", "uncertainty", "tail"), 0),
            (("selected",), "unlisted"),
            (("credit",), ""),
        ]:
            altered = deepcopy(packet)
            p = altered
            for part in path[:-1]:
                p = p[part]
            p[path[-1]] = value
            with self.assertRaises(ValueError):
                replay(altered, self.groups)
