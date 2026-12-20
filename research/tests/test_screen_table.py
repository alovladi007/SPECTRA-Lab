"""Verify actual Studio CSV output independently with the Python screen replay."""

import csv
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from research.replay_screen import check_table, replay

BUILD = """
import fs from 'node:fs'
import {gunzipSync} from 'node:zlib'
import {screenArchive,screenTable} from './apps/web/src/app/dashboard/research/screenArchive.ts'
import {screenCollection,split} from './apps/web/src/app/dashboard/research/crystalSelection.ts'
const read=p=>fs.readFileSync('services/analysis/app/research/atlas/'+p)
const links=JSON.parse(read('links.json'))
const geometry=JSON.parse(read('geometry.json'))
const manifest=JSON.parse(read('population.json')).manifest_sha256
const pairs={kind:'pairs',grade:'close',links,geometry}
const local={kind:'portable',records:JSON.parse(gunzipSync(read('portable.json.gz'))).map(split)}
for(const [name,source,query] of [['paired',pairs,''],['onhull',local,''],['empty',pairs,'missing-jid']]){
  const mode=Number(source===local)
  const filters={gap_min:0.5,gap_max:3,direct_margin:0.05,max_hull:mode?0:0.05,element:null,space_group:null}
  const selection=screenCollection(source,filters,query)
  const settings={mode,grade:'close',query,filters,page:0,complete:true}
  const result=screenArchive(settings,{geometry,manifest},selection)
  const base=process.argv[1]+'/'+name
  fs.writeFileSync(base+'.json',JSON.stringify(result))
  fs.writeFileSync(base+'.csv',screenTable(result))
}
"""


class ScreenTable(unittest.TestCase):
    def test_released_collections(self):
        node = shutil.which("node")
        if not node or tuple(
            map(int, subprocess.check_output([node, "--version"], text=True)[1:].split(".")[:2])
        ) < (22, 18):
            self.skipTest("Use Node 22.18 or later")
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            subprocess.run(
                [node, "--input-type=module", "--experimental-strip-types", "-e", BUILD, tmp],
                check=True,
                cwd=Path(__file__).resolve().parents[2],
            )
            for name, n in (("empty", 0), ("onhull", 22435), ("paired", 537)):
                with self.subTest(collection=name):
                    data = json.loads((folder / (name + ".json")).read_bytes())
                    self.assertEqual(replay(data), n)
                    check_table(data, folder / (name + ".csv"))
            path = folder / "paired.csv"
            pairs = json.loads((folder / "paired.json").read_bytes())
            with path.open(newline="") as f:
                rows = list(csv.reader(f))
            self.assertEqual(json.loads(rows[1][-2]), pairs["rows"][0]["mixture"])
            for line, column, value in [
                (0, 4, "meV"),
                (1, 4, "0.51270001"),
                (2, -1, "other"),
                (1, -2, "[]"),
            ]:
                altered = [r[:] for r in rows]
                altered[line][column] = value
                self.assert_rejected(path, altered, pairs)
            self.assert_rejected(path, rows[:-1], pairs)
            self.assert_rejected(path, rows + rows[-1:], pairs)
            self.assert_rejected(path, [rows[0], *reversed(rows[1:])], pairs)

    def assert_rejected(self, path, rows, report):
        with path.open("w", newline="") as f:
            csv.writer(f).writerows(rows)
        with self.assertRaises(ValueError):
            check_table(report, path)
