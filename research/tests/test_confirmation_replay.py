"""Cross-check the native Studio estimator and independent NumPy implementation."""

from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess
import unittest

from research.replay_wafer_confirmation import replay

ROOT = Path(__file__).resolve().parents[2]
GENERATE = """
import * as engine from './wafer.ts'
import {fixedAudit,lockAudit,confirmWafers} from './waferAudit.ts'
import {siteResiduals} from './waferResiduals.ts'
import {plans} from './waferStudy.ts'
const cases=[]
for(const radius of [100,150])for(const order of [1,2,3])for(const robust of [false,true]){
  const make=seed=>engine.benchmark(seed).map(r=>({...r,x:r.x*radius/150,y:r.y*radius/150}))
  const rows=make(413)
  const result=fixedAudit(rows,radius,order,robust,317,plans,[36],engine)
  const selected=lockAudit(rows,result,plans[order-1],36,1.5)
  const batch=confirmWafers(selected,[make(414),make(415).reverse()],engine)
  cases.push({...batch,siteResiduals:siteResiduals(batch),units:{positions:'mm',radius:'mm',vectors:'nm',coefficients:'nm',limit:'nm'},
    terms:engine.terms.slice(0,selected.frozen.x.length)})
}
console.log(JSON.stringify(cases))
"""


class ConfirmationReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        node = shutil.which("node")
        if not node or tuple(
            map(int, subprocess.check_output([node, "--version"], text=True)[1:].split(".")[:2])
        ) < (22, 18):
            raise unittest.SkipTest("Use Node 22.18 or newer for the Studio test")
        cls.cases = json.loads(
            subprocess.check_output(
                [node, "--input-type=module", "--experimental-strip-types", "-e", GENERATE],
                cwd=ROOT / "apps/web/src/app/dashboard/research",
            )
        )

    def test_parity(self):
        self.assertEqual(len(self.cases), 12)
        for data in self.cases:
            with self.subTest(
                order=data["protocol"]["order"],
                radius=data["protocol"]["radius"],
                robust=data["protocol"]["robust"],
            ):
                self.assertEqual(replay(data), (2, 42))

    def test_legacy_confirmation(self):
        data = deepcopy(self.cases[0])
        del data["siteResiduals"]
        self.assertEqual(replay(data), (2, 42))

    def test_corruption(self):
        base = self.cases[-1]
        for path in [
            ("protocol", "reserved", 0, "sector"),
            ("protocol", "frozen", "x", 4),
            ("results", 0, "rows", 0, "x"),
            ("results", 0, "refit", "residuals", 0, "dy"),
            ("results", 1, "transfer", "sectors", 2, "p95"),
            ("results", 0, "coeff", "y", 3),
            ("results", 1, "change"),
            ("siteResiduals", "transfer", "sites", 4, "meanY"),
            ("siteResiduals", "refit", "sites", 3, "variationRms"),
            ("siteResiduals", "transfer", "meanVectorRms"),
            ("siteResiduals", "refit", "totalRms"),
            ("siteResiduals", "marks"),
            ("withinLimit",),
            ("meanChange",),
            ("worstWafer",),
        ]:
            data = deepcopy(base)
            target = data
            for k in path[:-1]:
                target = target[k]
            target[path[-1]] += 1
            with self.subTest(path=path), self.assertRaises(ValueError):
                replay(data)
