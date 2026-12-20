"""Cross-language SEM checks on four dose images with known byte digests."""

from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from research.replay_sem import ATLAS, analyze, measure, replay, sources, sweep
from research.sem import read_bytes

GENERATE = """
import fs from 'node:fs'
import {
  original,measure,roughness,curvature,trimmed
} from './apps/web/src/app/dashboard/research/semModel.ts'
const {images}=JSON.parse(fs.readFileSync('services/analysis/app/research/atlas/sem.json'))
const out=[]
for(const [i,f] of images.entries())for(const bright of [true,false]){
  const block=2**i, endTrim=[0,16,40,128][i], threshold=[.5,.43,.57,.5][i]
  const m=measure(original(f),threshold,60,10,bright)
  const tracks=roughness(trimmed(m,endTrim),block)
  out.push({input:{url:f.url,dose:f.dose,sha256:f.sha256},
    pixel_nm:bright?1000/(f.bar[10]-f.bar[0]):400/m.pitch,
    calibration:bright?'scale ticks':'nominal pitch',threshold,block,endTrim,bright,
    units:'pixels except pixel_nm',roi:{margin:10,bottom:60},measurement:{
      vertical:m.vertical,level:m.level,profile:m.profile,edges:m.lines,
      meanWidth:m.width,pitch:m.pitch},tracks,model:tracks?curvature(tracks):null})
}
console.log(JSON.stringify(out))
"""


class BitmapChecks(unittest.TestCase):
    def test_sweep(self):
        data = json.loads((ATLAS / "sem_audit.json").read_bytes())
        self.assertEqual(sweep(data), (48, 240))
        data["rows"][0]["trims"][1]["bowNm"] += 0.01
        with self.assertRaisesRegex(ValueError, "bowNm"):
            sweep(data)

    def test_release_curve(self):
        # A changed dose table must fail even if all four bitmaps are intact.
        data = json.loads((ATLAS / "sem.json").read_bytes())
        data["curve"][0][1] += 1
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "sem.json").write_text(json.dumps(data))
            with patch("research.replay_sem.ATLAS", Path(folder)):
                with self.assertRaisesRegex(ValueError, "Different SEM release"):
                    sources()

    def test_missing_blocks(self):
        _, image, _ = sources()[0][60]
        field, m = measure(image, 0.5, True)
        field[:4] = 0
        tracks, _ = analyze(field, m, 4, 0)
        self.assertIsNotNone(tracks)
        self.assertLess(len(tracks["position"]), tracks["total"])
        self.assertIsNone(tracks["upperTail"])
        self.assertIsNone(tracks["null95"])
        field[: len(field) // 3] = 0
        self.assertEqual(analyze(field, m, 4, 0), (None, None))

    def test_inputs(self):
        with self.assertRaises(ValueError):
            read_bytes(b"BM")
        with self.assertRaisesRegex(ValueError, "contrast"):
            measure(np.zeros((480, 640)), 0.5, True)
        with self.assertRaisesRegex(ValueError, "Local images"):
            replay({"input": {"local": "test.png"}})


class SEMParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        node = shutil.which("node")
        if not node or tuple(
            map(int, subprocess.check_output([node, "--version"], text=True)[1:].split(".")[:2])
        ) < (22, 18):
            raise unittest.SkipTest("Use Node 22.18 or newer for Studio parity")
        cls.examples = json.loads(
            subprocess.check_output(
                [node, "--input-type=module", "--experimental-strip-types", "-e", GENERATE],
                cwd=Path(__file__).resolve().parents[2],
            )
        )

    def test_examples(self):
        self.assertEqual(len(self.examples), 8)
        for report in self.examples:
            with self.subTest(dose=report["input"]["dose"], bright=report["bright"]):
                n, blocks = replay(report)
                self.assertGreaterEqual(n, 3)
                self.assertGreaterEqual(blocks, 12)

    def test_scope_and_limits(self):
        original = self.examples[3]
        self.assertEqual(original["threshold"], 0.43)
        note = (
            "Intensity crossings with unresolved instrument blur. No automatic correction applied."
        )
        self.assertEqual(replay(original), replay(original | {"limits": note}))
        for patch in [
            {"limits": "Instrument blur corrected"},
            {"rows": []},
            {"imageProof": {}},
            {"calibration_nm": 0},
        ]:
            with self.subTest(change=patch), self.assertRaises(ValueError):
                replay(original | patch)
        audit = json.loads((ATLAS / "sem_audit.json").read_bytes())
        with self.assertRaises(ValueError):
            sweep(audit | {"limits": "Corrected"})
        with self.assertRaises(ValueError):
            replay(original | {"threshold": 0.43000000001})

    def test_corruption(self):
        for path in [
            ("input", "dose"),
            ("pixel_nm",),
            ("roi", "margin"),
            ("block",),
            ("endTrim",),
            ("measurement", "profile", 1),
            ("measurement", "edges", 0, 0),
            ("tracks", "tracked", 3, 0, 1),
            ("tracks", "position", 0),
            ("tracks", "rawEdge3s"),
            ("tracks", "null95"),
            ("tracks", "upperTail"),
            ("model", "withheld"),
            ("model", "coefficients", 0),
            ("model", "corrected", 2, 0),
        ]:
            data = deepcopy(self.examples[2])
            target = data
            for k in path[:-1]:
                target = target[k]
            target[path[-1]] += 1
            with self.subTest(path=path), self.assertRaises(ValueError):
                replay(data)
