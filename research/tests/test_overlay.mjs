import assert from 'node:assert/strict'
import {
  assess,
  fit,
  design,
  parseCSV,
  benchmark,
  csv,
} from '../../apps/web/src/app/dashboard/research/wafer.ts'
const data = benchmark()
assert.deepEqual(parseCSV(csv(data), 150), data)
for (const altered of [
  csv(data.slice(0, 20)),
  csv(data.concat(data[0])),
  csv(data).replace(',-', ' ,='),
])
  assert.throws(() => parseCSV(altered, 150))
assert.throws(() => parseCSV(csv(data), 100))
assert.throws(() =>
  fit(
    data.map((v) => ({ ...v, y: 0 })),
    150,
    1,
    true,
  ),
)
const exact = data.map(({ x, y }) => ({
  x,
  y,
  dx: 5 + (3 * x) / 150 + (2 * y) / 150,
  dy: 1 - (2 * x) / 150 + (6 * y) / 150,
}))
const c = assess(exact, 150, 1, true, 20)
for (const v of [c.blocked, c.planning, c.fitted]) assert(v.peak < 1e-10)
assert(Math.abs(c.coeff.x[1] - 3) < 1e-10)
const bad = exact.map((v, i) => (i ? v : { ...v, dx: 100 }))
assert(Math.abs(fit(bad, 150, 1, true).coeff.x[0] - 5) < 1e-5)
assert(Math.abs(fit(bad, 150, 1, false).coeff.x[0] - 5) > 0.1)
for (const order of [1, 2, 3]) {
  const r = assess(data, 150, order, true, 36)
  assert.equal(
    r.regions.reduce((s, v) => s + v.sites, 0),
    data.length,
  )
  assert.equal(new Set(r.selection).size, 36)
  assert.deepEqual(r.selection, design(exact, 150, order, 36))
  assert.equal(r.cv.filter(Boolean).length, data.length)
  console.log(order, data.length, r.raw.rms, r.blocked.rms, r.planning.rms)
}

import { commonHoldout } from '../../apps/web/src/app/dashboard/research/planComparison.ts'
import { plans } from '../../apps/web/src/app/dashboard/research/waferStudy.ts'
for (const order of [1, 2, 3]) {
  const results = plans.map((method) =>
    assess(data, 150, order, false, 36, method),
  )
  const { indices, scores } = commonHoldout(results)
  assert(indices.length >= data.length - 3 * 36)
  for (const [j, result] of results.entries()) {
    assert.equal(new Set(result.selection).size, 36)
    assert.deepEqual(result.selection, design(exact, 150, order, 36, plans[j]))
    assert.deepEqual(
      result.selection,
      design(data, 150, order, 64, plans[j]).slice(0, 36),
    )
    assert(indices.every((i) => !result.selection.includes(i)))
    const errors = indices.map((i) => result.predicted[i])
    const rms = Math.sqrt(
      errors.reduce((s, v) => s + v.dx ** 2 + v.dy ** 2, 0) / errors.length,
    )
    assert(Math.abs(scores[j].rms - rms) < 1e-10)
  }
}
const empty = commonHoldout(
  [0, 1].map((i) => ({
    strategy: plans[i],
    selection: [i],
    predicted: [
      { dx: 1, dy: 0 },
      { dx: 0, dy: 1 },
    ],
  })),
)
assert.deepEqual(empty.indices, [])
assert(empty.scores.every((v) => v.rms === null && v.p95 === null))

// Changing file order must preserve measured positions and fitted quantities,
// while exported vectors, weights and zero-based indices follow the input CSV.
const reversed = data.map((_, i) => data.length - i - 1)
const shuffled = data.map((_, i) => (i * 31) % data.length)
assert.equal(new Set(shuffled).size, data.length)
let invariant = 0
for (const order of [1, 2, 3])
  for (const robust of [true, false])
    for (const strategy of plans) {
      const first = assess(data, 150, order, robust, 36, strategy)
      for (const permutation of [reversed, shuffled]) {
        const input = permutation.map((i) => data[i])
        const changed = assess(input, 150, order, robust, 36, strategy)
        assert.deepEqual(
          changed.selection.map((i) => permutation[i]),
          first.selection,
        )
        for (const key of ['weights', 'residuals', 'predicted', 'cv']) {
          assert.deepEqual(
            changed[key],
            permutation.map((i) => first[key][i]),
          )
        }
        for (const key of [
          'coeff',
          'sparseCoefficients',
          'raw',
          'fitted',
          'blocked',
          'planning',
          'regions',
        ]) {
          assert.deepEqual(changed[key], first[key])
        }
        invariant++
      }
      const zeros = data.map((r) => ({
        ...r,
        x: r.x === 0 ? -0 : r.x,
        y: r.y === 0 ? -0 : r.y,
      }))
      assert.deepEqual(assess(zeros, 150, order, robust, 36, strategy), first)
    }
console.log(
  invariant,
  'permuted wafer fits are invariant, including original row indices and signed-zero sectors',
)
