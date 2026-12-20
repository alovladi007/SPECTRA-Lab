"""Validate locked plans, reference provenance and exact linkage to later wafer files."""

from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess
import unittest

from research.replay_wafer_plan import verify
from research.replay_wafer_geometry import replay_geometry

GENERATE = """
import {createHash} from 'node:crypto'
import * as engine from './wafer.ts'
import {fixedAudit,lockAudit,confirmWafers,serializePlan} from './waferAudit.ts'
import {plans,budgets} from './waferStudy.ts'
const out=[]
const maps=[]
for(const [i,seed] of [413,701391,2026,317,8197].entries()){
  const radius=i%2?100:150
  const make=s=>engine.benchmark(s).map(r=>({...r,x:r.x*radius/150,y:r.y*radius/150}))
  const rows=make(413)
  const report=fixedAudit(rows,radius,3-i%3,i%2===0,seed,plans,budgets,engine)
  const protocol=lockAudit(rows,report,plans[i%3],[36,60,120,28,14][i],2.75)
  const reference=i?'Imported CSV':'Simulation · seed 413'
  const text=serializePlan(reference,rows,protocol)
  const batch=confirmWafers(protocol,[make(414),make(415)],engine)
  const planSha256=createHash('sha256').update(text).digest('hex')
  const terms=engine.terms.slice(0,protocol.frozen.x.length)
  const {training,reserved,order}=protocol
  maps.push({planSha256,...engine.planGeometry(training,reserved,radius,order)})
  out.push([text,{reference,terms,...batch,planSha256,units:JSON.parse(text).units}])
}
console.log(JSON.stringify([out,maps]))
"""


class PlanReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        node = shutil.which("node")
        if not node or tuple(
            map(int, subprocess.check_output([node, "--version"], text=True)[1:].split(".")[:2])
        ) < (22, 18):
            raise unittest.SkipTest("Use Node 22.18 or newer")
        cls.samples, cls.geometry = json.loads(
            subprocess.check_output(
                [node, "--input-type=module", "--experimental-strip-types", "-e", GENERATE],
                cwd=Path(__file__).resolve().parents[2] / "apps/web/src/app/dashboard/research",
            )
        )

    def test_prediction_noise(self):
        for (text, report), diagnostics in zip(self.samples, self.geometry, strict=True):
            n = report["protocol"]["budget"]
            with self.subTest(n=n):
                self.assertEqual(replay_geometry(text.encode(), diagnostics), (n, 42))
        raw = self.samples[0][0].encode()
        for path in [("full", "pooled"), ("sites", 1, "factor"), ("omissions", 5, "after", "peak")]:
            changed = deepcopy(self.geometry[0])
            target = changed
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] += 0.05
            with self.subTest(path=path), self.assertRaises(ValueError):
                replay_geometry(raw, changed)
        with self.assertRaisesRegex(ValueError, "planSha256"):
            replay_geometry(raw, self.geometry[1])

    def test_linked_replay(self):
        for text, report in self.samples:
            digest, n, k = verify(text.encode(), report["planSha256"], report)
            self.assertEqual(digest, report["planSha256"])
            self.assertEqual(n, report["protocol"]["budget"])
            self.assertEqual(k, 42)

    def test_foreign_plan_and_amended_limit(self):
        text, report = self.samples[0]
        with self.assertRaisesRegex(ValueError, "different plan file"):
            verify(text.encode(), confirmation=self.samples[1][1])
        altered = deepcopy(report)
        altered["protocol"]["limit"] += 0.5
        with self.assertRaisesRegex(ValueError, "settings differ"):
            verify(text.encode(), confirmation=altered)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            verify(text.replace("2.75,", "3.75,").encode(), report["planSha256"])

    def test_corrupt_file(self):
        text, _ = self.samples[1]
        for path in [("training", 0, "dx"), ("reserved", 1, "sector"), ("frozen", "x", 0)]:
            data = json.loads(text)
            obj = data["protocol"]
            for k in path[:-1]:
                obj = obj[k]
            obj[path[-1]] += 1
            with self.subTest(path=path), self.assertRaises(ValueError):
                verify(json.dumps(data).encode())
        duplicate = text.replace('{"format":', '{"format":0,"format":', 1)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            verify(duplicate.encode())
        data = json.loads(self.samples[0][0])
        data["rows"][-1]["dx"] += 0.2
        with self.assertRaisesRegex(ValueError, "simulation"):
            verify(json.dumps(data).encode())
