"""Check both scale choices on the same grayscale crossings at 31 thresholds."""

from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess
import unittest

from research.replay_numeric import compare
from research.replay_sem_calibration import reference

JS = """
import fs from 'node:fs'
import assert from 'node:assert/strict'
import * as engine from './apps/web/src/app/dashboard/research/semModel.ts'
import {compareCalibration} from './apps/web/src/app/dashboard/research/semCalibration.ts'
const data=JSON.parse(fs.readFileSync('services/analysis/app/research/atlas/sem.json'))
const audit=JSON.parse(fs.readFileSync('services/analysis/app/research/atlas/sem_audit.json'))
const result=compareCalibration(data,engine)
for(const row of audit.rows){
  const frame=result.frames.find(r=>r.dose===row.dose)
  const line=frame.rows.find(r=>r.percent===row.cut*100)
  assert(Math.abs(line.ticksNm-row.cd)<1e-7)
  assert(Math.abs(line.nominalNm-row.cdNominal)<1e-7)
}
assert.throws(()=>compareCalibration({...data,images:data.images.slice(1)},engine))
data.images[0].bar[1]=data.images[0].bar[0]
assert.throws(()=>compareCalibration(data,engine))
console.log(JSON.stringify(result))
"""


class Calibration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.expected = reference()

    def test_combinations(self):
        self.assertEqual(len(self.expected["frames"]), 4)
        for f in self.expected["frames"]:
            self.assertEqual(len(f["rows"]), 31)
            self.assertGreater(f["change"]["min"], 0)
        for pair in self.expected["adjacent"]:
            self.assertEqual(pair["narrower"], 62)
            self.assertGreater(pair["independentMinNm"], 0)
            self.assertLessEqual(pair["independentMinNm"], pair["paired"]["min"])

    def test_studio(self):
        node = shutil.which("node")
        if not node or tuple(
            map(int, subprocess.check_output([node, "--version"], text=True)[1:].split(".")[:2])
        ) < (22, 18):
            self.skipTest("Requires Node 22.18+")
        actual = json.loads(
            subprocess.check_output(
                [node, "--input-type=module", "--experimental-strip-types", "-e", JS],
                cwd=Path(__file__).resolve().parents[2],
            )
        )
        compare("calibration", actual, self.expected)
        for keys in [
            ("frames", 1, "rows", 9, "nominalNm"),
            ("frames", 0, "scaleNmPerPx"),
            ("adjacent", 2, "independentMinNm"),
        ]:
            altered = deepcopy(actual)
            target = altered
            for k in keys[:-1]:
                target = target[k]
            target[keys[-1]] += 0.01
            with self.subTest(keys=keys), self.assertRaises(ValueError):
                compare("calibration", altered, self.expected)
