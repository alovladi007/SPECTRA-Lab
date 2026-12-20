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

// An exactly periodic 7 px bright line with a 13 px dark space, sampled at
// pixel centers. Half-height crossings lie halfway between adjacent pixels.
const ref = {
  width: 160,
  height: 120,
  image: Array.from({ length: 120 }, () =>
    Array.from({ length: 160 }, (_, i) =>
      i % 20 >= 4 && i % 20 < 11 ? 230 : 30,
    ),
  ),
}
const dark = measure(ref, 0.5, 0, 0, false)
assert.equal(dark.width, 13)
assert.equal(dark.lines.length, 7)
const rotation = {
  width: ref.height,
  height: ref.width,
  image: ref.image[0].map((_, i) => ref.image.map((r) => r[i])),
}
for (const [scan, vertical] of [
  [ref, true],
  [rotation, false],
]) {
  const m = measure(scan, 0.5, 0, 0)
  assert.equal(m.vertical, vertical)
  assert.equal(m.field.length, 120)
  assert.equal(m.profile.length, 160)
  assert.equal(m.pitch, 20)
  assert.equal(m.lines.length, 8)
  assert.equal(m.width, 7)
  assert.deepEqual(m.lines[0], [3.5, 10.5])
  const tracks = roughness(m)
  assert.equal(tracks.width3s, 0)
  assert.equal(tracks.rawEdge3s, 0)
  for (const cut of [0.35, 0.5, 0.65]) {
    const line = measure(scan, cut, 0, 0)
    const space = measure(scan, 1 - cut, 0, 0, false)
    assert(Math.abs(line.width - (8 - 2 * cut)) < 1e-10)
    assert(Math.abs(line.width + space.width - 20) < 1e-10)
  }
}
for (const m of [-1, 0.5, NaN, Infinity])
  assert.throws(() => measure(ref, 0.5, 0, m), /margins/)
for (const t of [NaN, Infinity, 0.19, 0.81, '0.5'])
  assert.throws(() => measure(ref, t, 0, 0), /threshold/)
assert.throws(() => measure({ ...ref, width: 159 }, 0.5, 0, 0), /dimensions/)
assert.throws(() => measure({ ...ref, height: 119 }, 0.5, 0, 0), /dimensions/)
for (const value of [-1, NaN, Infinity, 256]) {
  const copy = structuredClone(ref)
  copy.image[0][0] = value
  assert.throws(() => measure(copy, 0.5, 0, 0), /intensities/)
  // A discarded border has no influence on a valid field.
  assert.equal(measure(copy, 0.5, 0, 1).width, 7)
}
console.log(
  'Zero-margin widths, contrast complements, rotation and malformed scans passed',
)
