"""Exercise the independent audit replay with the Studio's actual numerical engine."""

from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess
import unittest

from research.replay_fixed_audit import verify

ROOT = Path(__file__).resolve().parents[2]
GENERATE = """
import * as engine from './wafer.ts'
import {fixedAudit,lockAudit,confirmWafers} from './waferAudit.ts'
import {plans,budgets} from './waferStudy.ts'
const [radius,order,robust,seed,short]=JSON.parse(process.argv[1])
const make=s=>engine.benchmark(s).filter((_,i)=>!short || i%3===1)
  .map(r=>({...r,x:r.x*radius/150,y:r.y*radius/150})).reverse()
const rows=make(413)
const report=fixedAudit(rows,radius,order,robust,seed,plans,budgets,engine)
const selected=lockAudit(rows,report,plans[order-1],36,1.5)
const batch=confirmWafers(selected,[make(414),make(415).reverse()],engine)
const terms=engine.terms.slice(0,selected.frozen.x.length)
const units={positions:'mm',radius:'mm',vectors:'nm',coefficients:'nm'}
const source='Simulated reference'
const audit={rows,terms,units,source,metric:'rms',selectedBudget:36,...report}
const confirm={reference:source,terms,...batch,units:{...units,limit:'nm'}}
console.log(JSON.stringify([audit,confirm]))
"""


class FixedAuditReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.node = shutil.which("node")
        if not cls.node or tuple(
            map(int, subprocess.check_output([cls.node, "--version"], text=True)[1:].split(".")[:2])
        ) < (22, 18):
            raise unittest.SkipTest("Use Node 22.18 or newer for the Studio test")

    def generate(self, *settings):
        return json.loads(
            subprocess.check_output(
                [
                    self.node,
                    "--input-type=module",
                    "--experimental-strip-types",
                    "-e",
                    GENERATE,
                    json.dumps(settings),
                ],
                cwd=ROOT / "apps/web/src/app/dashboard/research",
            )
        )

    def test_reconstruct(self):
        for i, seed in enumerate([413, 701391, 2026, 317, 8197]):
            for order in (1, 2, 3):
                short = i == 4
                args = (100 if i % 2 else 150, order, (i + order) % 2 == 0, seed, short)
                with self.subTest(settings=args):
                    audit, confirm = self.generate(*args)
                    count, held = verify(audit, confirm)
                    self.assertEqual(count, 15 if short else 27)
                    self.assertEqual(held, len(confirm["protocol"]["reserved"]))

    def test_inconsistent(self):
        original, link = self.generate(150, 3, True, 413, False)
        for path in [
            ("audit", 0, "index"),
            ("audit", 1, "sector"),
            ("candidates", 0),
            ("rows", original["audit"][0]["index"], "dx"),
            ("seed",),
            ("selectedBudget",),
            ("results", 0, "selection", 1),
            ("results", 5, "coeff", "x", 0),
            ("results", 6, "biasY"),
            ("results", 9, "residuals", 0, "index"),
            ("results", 11, "sectors", 2, "rms"),
        ]:
            data = deepcopy(original)
            target = data
            for part in path[:-1]:
                target = target[part]
            target[path[-1]] += 1
            with self.subTest(path=path), self.assertRaises(ValueError):
                verify(data)
        for index in (8, 17, 26):
            data = deepcopy(original)
            selection = data["results"][index]["selection"]
            selection[-1], selection[-2] = selection[-2], selection[-1]
            with self.subTest(index=index), self.assertRaisesRegex(ValueError, "step"):
                verify(data)
        for patch in [dict(selectedBudget=60), dict(source="other")]:
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                verify(original | patch, link)
        for change in [dict(seed=317), dict(strategy="coverage")]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                verify(original, link | dict(protocol=link["protocol"] | change))
