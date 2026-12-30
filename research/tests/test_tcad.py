"""Independent equilibrium limits, field signs, cross-runtime checks and tamper tests."""

import json
import math
import shutil
import subprocess
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from research.replay_numeric import read_json
from research.tcad import DEFAULT, NI, SI, Grid, analytic, bulk, replay, simulate


class MosCapacitor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stack = dict(DEFAULT, cells=96)
        cls.example = simulate(cls.stack, 100)

    def test_neutral_bulk(self):
        m = bulk(DEFAULT)
        self.assertAlmostEqual(m["p0_cm3"] * m["n0_cm3"] / NI**2, 1)
        self.assertAlmostEqual((m["p0_cm3"] - m["n0_cm3"]) / 1e16, 1)
        self.assertAlmostEqual(m["phiV"], 0.35807961)
        self.assertAlmostEqual(m["debyeNm"], 40.88454519)
        self.assertAlmostEqual(m["thermalV"], 0.025851999786, places=11)
        self.assertAlmostEqual(m["flatCap_F_m2"], 0.0012062006878, places=12)

    def test_flat_band(self):
        for substrate in ("p", "n"):
            stack = dict(DEFAULT, substrate=substrate)
            m = bulk(stack)
            p, _, nodes = Grid(stack, m).solve(0, profile=True)
            self.assertEqual(p["region"], "Flat band")
            for key in [
                "gate_C_m2",
                "back_C_m2",
                "silicon_C_m2",
                "balance_C_m2",
                "residual",
                "iterations",
            ]:
                self.assertEqual(p[key], 0)
            self.assertLess(abs(p["cap_F_m2"] - m["flatCap_F_m2"]) / m["cox_F_m2"], 1e-5)
            for node in nodes:
                self.assertEqual(node["density_C_m3"], 0)
                self.assertEqual(node["field_V_m"], 0)
                self.assertEqual(node["potentialV"], 0)
                # Linearized Poisson equation at flat band, with a grounded back contact.
                decay = math.sinh(32 - node["depthNm"] / m["debyeNm"]) / math.sinh(32)
                self.assertAlmostEqual(node["response"], decay * nodes[0]["response"], delta=2e-5)

    def test_nonlinear_response(self):
        report = self.example
        self.assertAlmostEqual(report["sweep"]["thresholdV"], 0.777956415557, places=10)
        m = report["sweep"]["material"]
        for row in report["sweep"]["rows"]:
            v = row["gateV"] - self.stack["flatBandV"]
            self.assertGreater(row["cap_F_m2"], 0)
            self.assertLess(row["cap_F_m2"], m["cox_F_m2"])
            self.assertLess(abs(row["balance_C_m2"]), 2e-12)
            self.assertLess(row["residual"], 1e-8)
            self.assertAlmostEqual(
                row["gate_C_m2"], (v - row["surfaceV"]) * m["cox_F_m2"], places=14
            )
            if abs(v) > 1e-10:
                step = 1e-5
                difference = (
                    analytic(m, v + step)["gate_C_m2"] - analytic(m, v - step)["gate_C_m2"]
                ) / (2 * step)
                self.assertAlmostEqual(
                    difference, row["exact"]["cap_F_m2"], delta=1e-8 * m["cox_F_m2"]
                )
        selected = report["selected"]
        p = selected["point"]
        self.assertEqual(p["region"], "Strong inversion")
        self.assertAlmostEqual(selected["profile"][0]["field_V_m"] * SI, p["gate_C_m2"], places=15)
        self.assertAlmostEqual(selected["centered_F_m2"], p["cap_F_m2"], delta=1e-7 * m["cox_F_m2"])
        errors = [abs(r["surfaceV"] - p["exact"]["surfaceV"]) for r in selected["refinement"]]
        for coarse, fine in zip(errors, errors[1:]):
            self.assertAlmostEqual(coarse / fine, 4, delta=0.02)

    def test_tampering(self):
        replay(read_json(json.dumps(self.example)))
        edits = [
            (("constants", "q_C"), 1.6e-19),
            (("stack", "logDoping"), True),
            (("stack", "cells"), 700),
            (("stack", "oxideNm"), -0.5),
            (("stepV",), 0.2),
            (("selected", "index"), 0.25),
            (("selected", "point", "region"), "Accumulation"),
            (("selected", "profile", 5, "response"), 0),
            (("selected", "profile", 1, "electrons_cm3"), 0),
            (("selected", "profile", 0, "field_V_m"), False),
            (("selected", "refinement", 1, "balance_C_m2"), -1e-13),
            (("selected", "centered_F_m2"), 0),
            (("sweep", "summary", "maxResidual"), -1e-10),
            (("sweep", "rows", 20, "gate_C_m2"), 0),
            (("sweep", "rows", 90, "cap_F_m2"), 0),
            (("sweep", "rows", 91, "exact", "surfaceV"), 0),
        ]
        for keys, v in edits:
            with self.subTest(keys=keys):
                altered = deepcopy(self.example)
                target = altered
                for k in keys[:-1]:
                    target = target[k]
                target[keys[-1]] = v
                with self.assertRaises(ValueError):
                    replay(altered)
        for raw in ['{"stepV":0,"stepV":1}', '{"x":1e999}', '{"x":NaN}']:
            self.assertRaises(ValueError, read_json, raw)

    def test_javascript_exports(self):
        node = shutil.which("node")
        if not node or tuple(
            map(int, subprocess.check_output([node, "-v"], text=True)[1:].split(".")[:2])
        ) < (22, 18):
            self.skipTest("Node 22.18 or later is needed to load the browser TypeScript solver")
        with tempfile.TemporaryDirectory() as directory:
            subprocess.run([node, Path(__file__).with_suffix(".mjs"), directory], check=True)
            paths = sorted(Path(directory).glob("*.json"))
            self.assertEqual(len(paths), 4)
            for path in paths:
                with self.subTest(path=path.name):
                    replay(read_json(path.read_bytes()))


if __name__ == "__main__":
    unittest.main()
