"""Exercise training boundaries and replay every Studio calibration CSV selection."""

import json
import shutil
import subprocess
import unittest
from pathlib import Path

import numpy as np

from research.phase_calibration import OUTPUT, adjusted, fit, priors
from research.replay_phase_calibration import replay
from research.replay_phase_transfer import reference

GENERATE = """
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {join,predictors,table} from './apps/web/src/app/dashboard/research/phaseCalibrationModel.ts'
const load=name=>JSON.parse(readFileSync('services/analysis/app/research/atlas/phase_'+name+'.json'))
const fit=load('calibration'), source=load('transfer')
for(const c of fit.cells) for(const k of predictors)
    console.log(JSON.stringify(table(fit,source,c.window,k)))
assert.throws(()=>table(fit,source,0,'model'))
assert.throws(()=>table(fit,source,25,'unknown'))
fit.cells[3].roster='wrong'
assert.throws(()=>join(fit,source))
"""


class Calibration(unittest.TestCase):
    def test_fit(self):
        p = np.array([0.1, 0.2, 0.5, 0.8, 0.9])
        y = np.array([0, 1, 0, 1, 1])
        shift = fit(p, y)
        q = adjusted(p, shift)
        self.assertAlmostEqual(q.mean(), y.mean())
        self.assertTrue(np.all(np.diff(q) > 0))
        self.assertAlmostEqual(fit(1 - p, 1 - y), -shift)
        for a, b in [(p, np.zeros(5)), (p, np.ones(5)), (p * 0, y), (p, y[1:])]:
            with self.assertRaises(ValueError):
                fit(a, b)

    def test_partition(self):
        rows = {"A": ("A", 2, 1, 0.5, 1), "B": ("B", 3, 0, 0.4, 2)}
        control = priors(rows)
        rows.update(C=("C", 0, 1, 0.3, 1), D=("D", 1, 1, 0.2, 1))
        self.assertEqual(control, priors(rows))
        self.assertAlmostEqual(control[1][1], 11 / 21)

    def test_baseline(self):
        frozen = reference()
        fit = json.loads(OUTPUT.read_bytes())
        self.assertEqual(len(fit["cells"]), 8)
        for c, s in zip(fit["cells"], frozen["cells"], strict=True):
            self.assertEqual(c["roster"], s["all"]["roster"])
            self.assertAlmostEqual(
                c["adjusted"]["constant"]["mean"], c["training"]["positive"] / c["training"]["n"]
            )
            if c["window"] == 50:
                self.assertAlmostEqual(c["adjusted"]["model"]["offset"], 0, places=12)
                self.assertAlmostEqual(c["versusFrozen"][0], 0, places=12)

    def test_browser_tables(self):
        node = shutil.which("node")
        if not node or tuple(
            map(int, subprocess.check_output([node, "-v"], text=True)[1:].split(".")[:2])
        ) < (22, 18):
            self.skipTest("Use Node 22.18+ to load TypeScript")
        output = subprocess.check_output(
            [node, "--input-type=module", "--experimental-strip-types", "-e", GENERATE],
            cwd=Path(__file__).resolve().parents[2],
        )
        tables = [json.loads(line) for line in output.splitlines()]
        selections = [(r["window"], r["predictor"]) for r in map(replay, tables)]
        self.assertEqual(
            selections,
            [
                (w, k)
                for w in [5, 10, 25, 50, 75, 100, 150, 200]
                for k in ["model", "spaceGroup", "constant"]
            ],
        )
        first = tables[0]
        for changed in [
            first.replace("Cavignac", "broken", 1),
            first.replace("6844", "6845", 1),
            first.replace('"model",1', '"model",0', 1),
            first + first,
            first.replace("0.2076307446339348", "NaN", 1),
        ]:
            self.assertNotEqual(changed, first)
            with self.assertRaises(ValueError):
                replay(changed)
