"""Gradient, partition, cohort and cross-runtime checks for the Discovery workspace."""

import copy
import json
import shutil
import sqlite3
import subprocess
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

from research.discovery import (
    MODEL,
    calibration,
    forward,
    initialize,
    partitions,
    read_inputs,
    verify,
)
from research.discovery_replay import replay
from research.discovery_shift import cases
from research.replay_numeric import read_json


class Discovery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = verify(read_json(MODEL.read_bytes()))

    def test_derivatives(self):
        rng = np.random.default_rng(18)
        ids = np.array([[0, 1, 2], [1, 2, 0]])
        f = np.array([[0.5, 0.25, 0.25], [0.2, 0.8, 0.0]])[..., None]
        target = np.array([-0.05, 0.35])
        p = initialize(rng, 3)
        _, grads = forward(p, ids, f, 0, target)
        for k, v in p.items():
            d = rng.standard_normal(v.shape)
            gradient = (d * grads[k]).sum()
            eps = 1e-6
            up = forward({**p, k: v + d * eps}, ids, f, 0, target)[0]
            down = forward({**p, k: v - d * eps}, ids, f, 0, target)[0]
            self.assertAlmostEqual(gradient, (up - down) / (2 * eps), places=8, msg=k)
        pred = forward(p, ids, f, 0)
        ids[1, 2] = 1  # padding
        np.testing.assert_allclose(pred, forward(p, ids[:, ::-1], f[:, ::-1], 0), atol=1e-14)

    def test_split(self):
        rows = read_inputs()
        self.assertEqual([len(rows), sum(r.size for r in rows)], [24865, 74698])
        seen = set()
        for name, ix in partitions(rows).items():
            systems = {rows[i].system for i in ix}
            self.assertFalse(seen.intersection(systems))
            seen.update(systems)
            self.assertEqual(len(systems), self.data["splits"][name]["systems"])
        self.assertEqual(len(seen), 18314)
        self.assertEqual(len(self.data["elements"]), 84)
        self.assertEqual(self.data["calibration"][1]["systems"], 1674)
        self.assertLess(self.data["metrics"]["graph"]["mae"], 0.026)
        self.assertGreater(self.data["metrics"]["ridge"]["mae"], 0.19)

    def test_source_digest(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "phase-agree.csv").write_text("unexpected")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                read_inputs(path)

    def test_grouped_calibration(self):
        # One difficult composition can spoil simultaneous coverage of its whole system.
        errors = np.arange(1.0, 21)
        levels = calibration(
            errors,
            list(range(20)),
            np.array([1, 20, 3, 2]),
            ["a", "a", "b", "b"],
        )
        self.assertEqual(levels[1], dict(level=90, rank=19, radius=19.0, systems=1, rows=3))
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            calibration([1], ["a"], np.array([1]), ["a"])

    def test_transfer(self):
        transfer = self.data["transfer"]
        counts = transfer["counts"]
        groups = transfer["cohorts"]
        self.assertEqual((counts["calculations"], counts["compositions"]), (5777914, 3258894))
        self.assertEqual(sum(g["n"] for g in groups.values()), 327630)
        self.assertEqual(counts["heldOut"], sum(g["n"] for g in groups.values()) + 67)
        self.assertEqual(
            groups["selected"]["inside"], [c["rows"] for c in self.data["calibration"]]
        )
        self.assertAlmostEqual(groups["selected"]["mae"], self.data["metrics"]["graph"]["mae"])
        self.assertGreater(groups["noPass"]["mae"], 0.67)
        if "general" in self.data:
            broad = self.data["general"]
            self.assertEqual(sum(s["compositions"] for s in broad["splits"].values()), 92017)
            self.assertLess(groups["noPass"]["generalMAE"], groups["noPass"]["mae"])
            self.assertGreater(groups["noPass"]["generalInside90"], groups["noPass"]["inside"][1])
            self.assertLessEqual(transfer["generalSystems90"], transfer["systems"])
            self.assertGreater(transfer["generalSystems90"] / transfer["systems"], 0.85)
        # Exercise SQL on actual held-out rows. No external index required.
        source = read_inputs()
        chosen = [r for r in source if not r.fold][:8]
        with sqlite3.connect(":memory:") as db:
            db.execute(
                "CREATE TABLE material(composition,system,id,formation,shard,ordinal,gap,direct,hull)"
            )
            for i, r in enumerate(chosen):
                for j in range(2):
                    db.execute(
                        "INSERT INTO material VALUES (?,?,?,?,?,?,?,?,?)",
                        (
                            r.key,
                            r.system,
                            r.identifier + str(j),
                            None if i == 0 else r.formation + j * (0.051 if i == 1 else 0.05),
                            r.shard,
                            r.ordinal,
                            None if i == 2 else 1.0,
                            1.10 if i == 3 else 1.05,
                            0.05,
                        ),
                    )
            counts = Counter()
            scored = dict((r.key, k) for k, r in cases(db, set(self.data["elements"]), counts))
            self.assertEqual(counts["missingFormation"], 1)
            self.assertEqual(counts["unknownScreen"], 1)
            self.assertEqual(scored[chosen[1].key], "single")
            self.assertEqual(scored[chosen[3].key], "noPass")
            self.assertEqual(scored[chosen[4].key], "selected")

    def test_model_export_exact(self):
        release = read_json(MODEL.read_bytes())
        replay(release, self.data)
        yb = release["elements"].index("Yb")
        self.assertFalse(any("Yb" in row[0] for row in release["test"]))
        for path, reason in (
            (("networks", 0, "parameters", "embedding", yb, 0), "Screened network fingerprint"),
            (("general", "network", "parameters", "embedding", yb, 0), "Broad network fingerprint"),
            (("center",), "Model package differs"),
            (("general", "center"), "Model package differs"),
            (("general", "support", yb, 1), "Model package differs"),
            (("ridge", "weights", yb), "Model package differs"),
            (("test", 0, 2), "Model package differs"),
        ):
            with self.subTest(field=path):
                altered = copy.deepcopy(release)
                target = altered
                for key in path[:-1]:
                    target = target[key]
                target[path[-1]] += 1e-9
                with self.assertRaisesRegex(ValueError, reason):
                    replay(altered, self.data)

    def test_exports(self):
        node = shutil.which("node")
        if not node or tuple(
            map(int, subprocess.check_output([node, "-v"], text=True)[1:].split(".")[:2])
        ) < (22, 18):
            self.skipTest("Use Node 22.18+ to load TypeScript")
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "packets.json"
            js = Path(__file__).with_suffix(".mjs")
            subprocess.run([node, str(js), str(output)], check=True)
            packets = json.loads(output.read_bytes())
        self.assertEqual(len(packets), 9 if "general" in self.data else 8)
        for item in packets:
            replay(item, self.data)
        for i, field, value in (
            (0, "hits", 0),
            (1, "credit", ""),
            (2, "selected", "bad"),
            (3, "ridgeOrder", []),
            (4, "modelSHA256", "changed"),
            (5, "replace", "Fe"),
        ):
            tampered = copy.deepcopy(packets[i])
            tampered[field] = value
            with self.assertRaises(ValueError):
                replay(tampered, self.data)
        packets[0]["candidates"][0]["graph"] += 0.01
        packets[-2]["alternatives"][2]["outside"].append("Na")
        packets[-1]["windows"][3]["graphOrder"].reverse()
        for item in [packets[0], packets[-2], packets[-1]]:
            with self.assertRaises(ValueError):
                replay(item, self.data)


if __name__ == "__main__":
    unittest.main()
