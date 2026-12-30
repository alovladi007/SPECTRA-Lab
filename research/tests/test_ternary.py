"""Check the published atlas against its binary edges and a separate LP solver."""

import json
from pathlib import Path
import re
import shutil
import subprocess
import unittest
import warnings

import numpy as np
from scipy.optimize import OptimizeWarning, linprog

from research.ternary import ATLAS, ENERGY_TOLERANCE, SYSTEMS, subsystems, surface

ROOT = Path(__file__).resolve().parents[2]


def composition(key):
    return {s: int(n) for s, n in re.findall(r"([A-Z][a-z]?)(\d+)", key)}


class Ternary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.atlas = json.loads((ATLAS / "ternary.json").read_bytes())

    def test_pbe_coverage_and_shared_edges(self):
        catalog = json.loads((ATLAS / "materials.json").read_bytes())
        for key in ("doi", "sha256", "database_sha256"):
            self.assertEqual(self.atlas["source"][key], catalog["sources"]["pbe"][key])
        self.assertEqual(set(self.atlas["systems"]), SYSTEMS.keys())
        distinct, shared = {}, []
        for system, data in self.atlas["systems"].items():
            rows = data["rows"]
            self.assertEqual(len({r[0] for r in rows}), len(rows))
            self.assertEqual({"-".join(composition(r[0])) for r in rows}, set(subsystems(system)))
            for row in rows:
                self.assertEqual(distinct.setdefault(row[0], row), row)
                self.assertTrue(row[1].startswith("agm") and row[4] >= 1)
            for edge in subsystems(system):
                if edge not in catalog["systems"]:
                    continue
                shared.append(edge)
                elements = set(edge.split("-"))
                actual = [r for r in rows if composition(r[0]).keys() <= elements]
                self.assertCountEqual(actual, catalog["systems"][edge])
        self.assertGreaterEqual(len(shared), 6)
        self.assertEqual(len(distinct), 708)
        self.assertEqual(sum(row[4] for row in distinct.values()), 3662)

    def test_surface_rebuilds(self):
        for system, data in self.atlas["systems"].items():
            rows = data["rows"]
            self.assertEqual(surface(system, rows), data["facets"])
            with self.assertRaises(ValueError):
                surface(system, rows[1:])  # missing a pure endpoint
            with self.assertRaises(ValueError):
                surface(system, rows + [rows[0]])  # duplicate composition

    @unittest.skipUnless(shutil.which("node"), "needs Node 22.18+")
    def test_browser_model_vs_linear_program(self):
        output = subprocess.check_output(
            ["node", "--experimental-strip-types", "research/tests/test_ternary.mjs", "--emit"],
            cwd=ROOT,
        )
        cases = json.loads(output)
        self.assertEqual(len(cases), len(SYSTEMS) * 5)
        for case in cases:
            # Directly optimize over all composition minima. No hull facets,
            # supporting planes, or barycentric calculations enter the LP.
            system = case["name"]
            rows = self.atlas["systems"][system]["rows"]
            elements = system.split("-")
            x = np.array(
                [[composition(row[0]).get(e, 0) for e in elements] for row in rows], dtype=float
            )
            target = np.array(case["target"])
            with warnings.catch_warnings():
                # SciPy forwards the single-thread limit to HiGHS.
                warnings.filterwarnings(
                    "ignore",
                    message=r"Unrecognized options detected: .*threads.*",
                    category=OptimizeWarning,
                )
                solution = linprog(
                    [r[2] for r in rows],
                    A_eq=x.T / x.sum(axis=1),
                    b_eq=target / target.sum(),
                    method="highs-ds",
                    options={
                        "threads": 1,
                        "primal_feasibility_tolerance": 1e-10,
                        "dual_feasibility_tolerance": 1e-10,
                    },
                )
            self.assertTrue(solution.success, solution.message)
            self.assertAlmostEqual(case["energy"], solution.fun, delta=ENERGY_TOLERANCE, msg=case)
