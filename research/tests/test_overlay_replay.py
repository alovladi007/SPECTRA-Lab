"""Cross-check complete Studio overlay JSON for reordered and sparse real-coordinate grids."""

from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess
import unittest

from research.replay_overlay import verify

GENERATE = """
import {assess, benchmark, terms} from './wafer.ts'
import {plans} from './waferStudy.ts'
import {commonHoldout} from './planComparison.ts'
const cases=[]
for(const radius of [100,150]) for(const order of [1,2,3]) for(const robust of [false,true]){
  const rows=benchmark().map(r=>({...r,x:r.x*radius/150,y:r.y*radius/150}))
  if(!robust) rows.reverse()
  if(radius===100 && order===1) rows.splice(0,rows.length,...rows.filter((_,i)=>i%4===0))
  const budget=rows.length<100 ? 48 : order===2 ? 120 : 36
  const results=plans.map(plan=>assess(rows,radius,order,robust,budget,plan))
  const analysis=results[order-1]
  cases.push({rows,analysis,terms:terms.slice(0,analysis.coeff.x.length),commonHoldout:commonHoldout(results),
    source:radius===150 && robust?'Simulation · seed 413':'Imported CSV',
    units:{radius:'mm',positions:'mm',overlay:'nm'},coordinates:'u = x/radius, v = y/radius',
    designOrder:'y then x ascending'})
}
console.log(JSON.stringify(cases))
"""


class OverlayReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        node = shutil.which("node")
        if not node or tuple(
            map(int, subprocess.check_output([node, "--version"], text=True)[1:].split(".")[:2])
        ) < (22, 18):
            raise unittest.SkipTest("Use Node 22.18 or newer")
        cls.cases = json.loads(
            subprocess.check_output(
                [node, "--input-type=module", "--experimental-strip-types", "-e", GENERATE],
                cwd=Path(__file__).resolve().parents[2] / "apps/web/src/app/dashboard/research",
            )
        )

    def test_all_geometries(self):
        for i, data in enumerate(self.cases):
            with self.subTest(i=i):
                self.assertEqual(
                    verify(data), (len(data["rows"]), len(data["commonHoldout"]["indices"]))
                )
        previous = deepcopy(self.cases[-1])
        previous.pop("designOrder")
        self.assertEqual(verify(previous), verify(self.cases[-1]))
        previous["commonHoldout"] = None
        self.assertEqual(verify(previous), (213, None))

    def test_changed_score_or_selection(self):
        for path in [
            ("analysis", "cv", 0, "dx"),
            ("analysis", "residuals", 0, "dy"),
            ("analysis", "predicted", 2, "dx"),
            ("analysis", "weights", 1),
            ("analysis", "regions", 1, "median"),
            ("analysis", "sparseCoefficients", "x", 0),
            ("analysis", "planning", "p95"),
            ("analysis", "selection", 0),
            ("commonHoldout", "indices", 0),
            ("commonHoldout", "scores", 1, "rms"),
            ("commonHoldout", "scores", 0, "selection", 0),
            ("rows", 0, "dy"),
        ]:
            data = deepcopy(self.cases[-1])
            current = data
            for key in path[:-1]:
                current = current[key]
            current[path[-1]] += 1
            with self.subTest(path=path), self.assertRaises(ValueError):
                verify(data)
