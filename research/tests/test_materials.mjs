import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import {
  reduced,
  display,
  envelope,
  mixture,
  request,
  localSearch,
  initial,
  sources,
} from '../../apps/web/src/app/dashboard/research/materialModel.ts'

const data = JSON.parse(
  readFileSync('services/analysis/app/research/atlas/materials.json'),
)
for (const [k, v] of Object.entries(data.formulas)) {
  assert.equal(reduced(v), k)
  assert.equal(reduced(display(k)), k)
}
for (const invalid of [
  'Xx2N',
  'Na0Cl',
  'Ba.5TiO3',
  '41',
  'Ti-1',
  'NaCl\n',
  'Xx',
  'Co(Co)',
  'Fe2O3+',
]) {
  assert.throws(() => reduced(invalid))
}
assert.equal(display('Ge11O21'), 'Ge11O21')
assert.equal(reduced('Si2Si2C4'), 'C1Si1')
assert.throws(() => request({ ...initial, space_group: '227.5' }))
assert.throws(() => request({ ...initial, element: 'Q' }))
assert.throws(() => request({ ...initial, gap_min: '2', gap_max: '1' }))
for (const source of sources) {
  const filters = {
    ...initial,
    formula: '',
    gap_min: '0',
    max_hull: '0.05',
    element: 'Si',
  }
  const records = localSearch(data, source, filters)
  assert.deepEqual(
    records.map((r) => r.id),
    data.rows
      .filter(
        (r) =>
          r.source === source &&
          r.system.split('-').includes('Si') &&
          r.gap !== null &&
          r.gap >= 0 &&
          r.hull !== null &&
          r.hull >= 0 &&
          r.hull <= 0.05,
      )
      .map((r) => r.id)
      .sort(),
  )
  assert.deepEqual(
    localSearch(data, source, initial),
    localSearch(data, source, { ...initial, formula: 'As4Ga4' }),
  )
}
// An independent, exhaustive two-phase minimizer over all source pairs.
let comparisons = 0
for (const [system, rows] of Object.entries(data.systems)) {
  const { points, hull } = envelope(system, rows)
  assert.equal(points.length, rows.length)
  for (const x of [
    ...points.map((p) => p.x),
    ...Array.from({ length: 101 }, (_, i) => i / 100),
  ]) {
    const mix = mixture(hull, x)
    let best = Infinity
    for (const a of points)
      for (const b of points) {
        if (a.x > x || b.x < x || b.x === a.x) continue
        best = Math.min(best, (a.y * (b.x - x) + b.y * (x - a.x)) / (b.x - a.x))
      }
    assert(Math.abs(mix.energy - best) < 1e-9)
    assert(
      Math.abs(
        mix.left.x * mix.leftFraction + mix.right.x * mix.rightFraction - x,
      ) < 1e-12,
    )
    comparisons++
  }
}
assert.throws(() => envelope('Al-N', [['Al1', 'a', 0, 0, 1]]))
assert.throws(() => mixture([], 1.2))
console.log(
  'Matched',
  comparisons,
  'exhaustive lever-rule checks across',
  Object.keys(data.systems).length,
  'binary systems',
)
