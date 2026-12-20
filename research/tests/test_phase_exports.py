"""Replay real TypeScript exports in Python and reject altered evidence."""

import json
import shutil
import subprocess
import unittest
from copy import deepcopy
from pathlib import Path

from research.replay_phase_risk import replay as population
from research.replay_phase_triage import replay as triage
from research.sources import ATLAS

ROOT = Path(__file__).resolve().parents[2]
GENERATE = """
import {readFileSync} from 'node:fs'
import {packet,summarize} from './apps/web/src/app/dashboard/research/phaseRiskModel.ts'
import {reviewPacket} from './apps/web/src/app/dashboard/research/phaseModel.ts'
const read=name=>JSON.parse(readFileSync('services/analysis/app/research/atlas/'+name+'.json'))
const data=read('phase_risk'), model=read('phase_triage')
for(const s of data.screens.keys()){
  for(let b=-1;b<data.bins.length;b++){
    for(const [w,cell] of summarize(data,s,b).entries()){
      for(const k of ['mixed','agree']){
        const choices=cell.examples[k]
        console.log(JSON.stringify(packet(data,s,b,w,k,choices[0]??'')))
      }
    }
  }
}
for(const [capacity,rank] of [[1,1],[196,1],[196,196],[1957,1957]]){
  console.log(JSON.stringify(reviewPacket(model,capacity,rank,data.credit)))
}
"""


class PhaseExports(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        node = shutil.which("node")
        if not node or tuple(
            map(int, subprocess.check_output([node, "-v"], text=True)[1:].split(".")[:2])
        ) < (22, 18):
            raise unittest.SkipTest("Use Node 22.18+ to load TypeScript")
        data = json.loads((ATLAS / "phase_risk.json").read_bytes())
        cls.count = cls.budgets = 0
        with subprocess.Popen(
            [node, "--input-type=module", "--experimental-strip-types", "-e", GENERATE],
            cwd=ROOT,
            stdout=subprocess.PIPE,
        ) as child:
            for line in child.stdout:
                packet = json.loads(line)
                if "settings" in packet:
                    population(packet, data)
                    cls.count += 1
                    if packet["example"] and packet["settings"]["step"] == 4:
                        cls.study = packet
                else:
                    triage(packet)
                    cls.budgets += 1
                    if packet["rank"] == 196:
                        cls.review = packet
            if child.wait() != 0:
                raise RuntimeError("Browser export generator failed")

    def test_all_controls(self):
        self.assertEqual((self.count, self.budgets), (432, 4))

    def test_population_tampering(self):
        for field in ["manifest", "transition", "source", "classification", "window", "missing"]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                d = deepcopy(self.study)
                if field == "manifest":
                    d["manifest"] = "0" * 64
                elif field == "transition":
                    d["series"][4]["transitions"][2][3] += 1
                elif field == "source":
                    d["example"][0]["ordinal"] += 1
                elif field == "classification":
                    d["example"][0]["result"] = "Unverified"
                elif field == "window":
                    d["window"] += 1
                else:
                    d["example"].pop()
                population(d)

    def test_model_tampering(self):
        for field in ["tie", "input", "rank", "score", "witness", "budget"]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                d = deepcopy(self.review)
                if field == "tie":
                    d["result"]["priorBoundary"]["high"] += 1
                elif field == "input":
                    d["calculation"]["terms"][0]["raw"] += 0.001
                elif field == "rank":
                    d["rank"] = 0
                elif field == "score":
                    d["selected"]["score"] += 0.01
                elif field == "witness":
                    d["result"]["model"][0]["witness"][0] = "unknown"
                else:
                    d["result"]["capacity"] = True
                triage(d)
