import fs from 'node:fs'
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import {
  original,
  measure,
  roughness,
  curvature,
} from '../../apps/web/src/app/dashboard/research/semModel.ts'
const d = JSON.parse(
  fs.readFileSync(
    new URL(
      '../../services/analysis/app/research/atlas/sem.json',
      import.meta.url,
    ),
  ),
)
for (const f of d.images) {
  assert.equal(
    createHash('sha256').update(Buffer.from(f.bmp, 'base64')).digest('hex'),
    f.sha256,
  )
  const scan = original(f)
  for (const [i, t] of [0.35, 0.5, 0.65].entries()) {
    const m = measure(scan, t)
    assert.equal(m.vertical, f.vertical)
    for (const name of ['width', 'pitch'])
      assert(Math.abs(m[name] - f.checks[i][name]) < 1e-7)
    const run = roughness(m)
    assert(run && run.rawEdge3s >= 0 && run.width3s >= 0)
    const fit = curvature(run)
    assert(fit.fraction >= 0 && fit.fraction <= 1.0000001)
  }
}
assert.throws(() =>
  measure(
    {
      image: Array.from({ length: 120 }, () => Array(100).fill(0)),
      width: 100,
      height: 120,
    },
    0.5,
    0,
  ),
)
const position = Array.from({ length: 41 }, (_, i) => i)
const signal = position.map((x) => 0.4 * ((x / 20 - 1) ** 2 - 0.35))
const identical = Array(4).fill(signal)
const result = curvature({ position, center: identical, common: signal })
assert(
  Math.abs(result.pooled - 0.4) < 1e-10 &&
    Math.abs(result.withheld - 1) < 1e-10,
)
console.log(
  'SEM source digests, Python edge parity and known bow recovery passed',
)
