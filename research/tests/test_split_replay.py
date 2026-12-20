"""Use the native numerical engine to test all three comparison metrics."""

from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess
import unittest

from research.replay_wafer_splits import replay

GENERATE = """
import * as engine from './wafer.ts'
import {compareSplits,summarizeSplits} from './waferAudit.ts'
import {plans} from './waferStudy.ts'
const samples=[]
for (const metric of ['rms','p95','peak','zero']){
 const rows=engine.benchmark().map(r=>metric==='zero'?{...r,dx:0,dy:0}:r)
 const result=compareSplits(rows,150,3,true,36,plans,engine)
 const stats=summarizeSplits(result,metric==='zero'?'peak':metric)
 const units={positions:'mm',radius:'mm',vectors:'nm',coefficients:'nm',errors:'nm'}
 samples.push({version:1,...result,...stats,rows,units})
}
console.log(JSON.stringify(samples))
"""


class SplitReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        node = shutil.which("node")
        if not node or tuple(
            map(int, subprocess.check_output([node, "--version"], text=True)[1:].split(".")[:2])
        ) < (22, 18):
            raise unittest.SkipTest("Use Node 22.18 or newer for the Studio test")
        cls.samples = json.loads(
            subprocess.check_output(
                [node, "--input-type=module", "--experimental-strip-types", "-e", GENERATE],
                cwd=Path(__file__).resolve().parents[2] / "apps/web/src/app/dashboard/research",
            )
        )

    def test_scores(self):
        for sample in self.samples:
            self.assertEqual(replay(sample), (15, 138))
        self.assertEqual([r["wins"] for r in self.samples[-1]["summary"]], [5, 5, 5])

    def test_mismatch(self):
        for path in [
            ("splits", 1, "seed"),
            ("splits", 2, "order"),
            ("splits", 3, "results", 0, "selection", 4),
            ("splits", 4, "results", 2, "sectors", 4, "p95"),
            ("budget",),
            ("overlap", 0, 2),
            ("leastShared",),
            ("mostShared",),
            ("unique",),
            ("summary", 1, "wins"),
            ("summary", 2, "mean"),
            ("summary", 0, "errors", 4),
        ]:
            data = deepcopy(self.samples[0])
            target = data
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] += 1
            with self.subTest(path=path), self.assertRaises(ValueError):
                replay(data)
