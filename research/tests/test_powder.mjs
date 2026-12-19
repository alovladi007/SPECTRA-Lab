import fs from 'node:fs'
import assert from 'node:assert/strict'
import {
  parseScan,
  traceCsv,
  solve,
  synthetic,
} from '../../apps/web/src/app/dashboard/research/powderModel.ts'
const data = JSON.parse(
  fs.readFileSync(
    new URL(
      '../../services/analysis/app/research/atlas/powder.json',
      import.meta.url,
    ),
  ),
)
assert.equal(
  data.reference.length + Object.keys(data.excluded).length,
  data.rows,
)
for (const [a, b, portion, shift] of [
  ['GaN', 'AlN', 0.3, 0.15],
  ['CdTe', 'Ag2BBr', 0.35, -0.2],
  ['ZnO', 'InP', 0.3, 0],
  ['Cu2O', 'GaN', 0.4, -0.05],
]) {
  const raw = synthetic(data, a, b, portion, shift, 0.02)
  const scan = parseScan(traceCsv(raw)).raw
  assert(raw.every((v, i) => Math.abs(v - scan[i]) < 1e-7))
  const { hits, best, gain, fit, y } = solve(data, scan)
  assert.deepEqual(
    [best.a, best.b].map((i) => data.reference[i][0]).sort(),
    [a, b].sort(),
  )
  assert(Math.abs(best.shift * 0.05 - shift) < 1e-9)
  assert(gain > 0.04 && best.explained <= 1 && hits[0].score <= 1)
  const residual = fit.reduce((err, v, i) => err + (y[i] - v) ** 2, 0)
  assert(Math.abs(1 - residual - best.explained) < 1e-8)
}
const raw = traceCsv(synthetic(data, 'GaN', 'AlN', 0.3, 0, 0))
for (const bad of [
  '',
  raw.replace('intensity', 'nm'),
  raw.replace('5.05,', '4.95,'),
  raw.replace('5.05,', '5.05,-'),
  raw.replace('5.10,', '5.10,NaN'),
  raw.slice(0, 80),
  traceCsv(Array(1701).fill(0)),
])
  assert.throws(() => parseScan(bad))
assert.throws(() => solve(data, Array(1701).fill(0.5)))
console.log(
  'Diffraction scan parsing, two-phase inversions, shifts and residual checks passed',
)
const partial = synthetic(data, 'GaN', 'AlN', 0.3, 0.15, 0.02)
const restricted = solve(data, partial, 0.1, 6, [160, 1350])
assert.equal(restricted.best.shift, 3)
assert.deepEqual(
  [restricted.best.a, restricted.best.b]
    .map((i) => data.reference[i][0])
    .sort(),
  ['AlN', 'GaN'],
)
assert.deepEqual(
  solve(
    data,
    partial.map((v, i) => (i < 160 || i > 1350 ? 1e9 : v)),
    0.1,
    6,
    [160, 1350],
  ),
  restricted,
)
assert.throws(() => solve(data, partial, 0.1, 6, [0, 500]))

const masked = parseScan(traceCsv(partial, [160, 1350]))
assert.deepEqual(masked.span, [160, 1350])
assert.throws(() => parseScan(traceCsv(partial, [160, 750])))
