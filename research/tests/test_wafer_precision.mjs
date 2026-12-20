// Test the current Studio geometry diagnostic against the released smooth
// and edge-noise simulations. All audit targets are exact cubic fields.
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { createHash } from 'node:crypto'
import {
  design,
  fit,
  planGeometry,
} from '../../apps/web/src/app/dashboard/research/wafer.ts'
import {
  auditError,
  firstSeed,
  plans,
  radius,
  scenarios,
  trial,
} from '../../apps/web/src/app/dashboard/research/waferStudy.ts'

const path = 'services/analysis/app/research/atlas/overlay_study.json'
const raw = readFileSync(path)
const release = JSON.parse(readFileSync('research/release.json'))
assert.equal(
  createHash('sha256').update(raw).digest('hex'),
  release.artifacts[path],
)
const original = JSON.parse(raw)
assert.equal(original.firstSeed, firstSeed)
assert.equal(original.n, 4096)
const initial = trial(firstSeed, 0)
const zero = initial.audit.map((r) => ({ ...r, dx: 0, dy: 0 }))
const budget = 36
const order = 3
const mean = (values) => values.reduce((a, b) => a + b, 0) / values.length

// Use a unit impulse in each measurement to get the influence of its
// component on the predictions. The diagonal noise variances may differ.
const designs = plans.map((plan) => {
  const selection = design(initial.rows, radius, order, budget, plan)
  const rows = selection.map((i) => initial.rows[i])
  const info = planGeometry(rows, initial.audit, radius, order)
  const contribution = rows.map(({ x, y }, i) => {
    const impulse = rows.map((r, j) => ({ ...r, dx: Number(i === j), dy: 0 }))
    const { coeff } = fit(impulse, radius, order, false)
    const energy = auditError(zero, coeff).rms ** 2
    const r2 = (x * x + y * y) / (radius * radius)
    return { energy, edge: energy * (1 + 3 * r2 ** 2) ** 2 }
  })
  const sum = (key) => contribution.reduce((acc, row) => acc + row[key], 0)
  assert(Math.abs(sum('energy') - info.full.pooled ** 2) < 1e-12)
  return { plan, selection, uniform: info.full.pooled ** 2, edge: sum('edge') }
})
for (const scenario of [0, 2]) {
  const series = plans.map(() => [])
  for (let k = 0; k < original.n; k++) {
    const { rows, audit } = trial(firstSeed + k, scenario)
    for (const [i, { selection }] of designs.entries()) {
      const { coeff } = fit(
        selection.map((j) => rows[j]),
        radius,
        order,
        false,
      )
      series[i].push(auditError(audit, coeff).rms)
    }
  }
  for (const [i, { plan, uniform, edge }] of designs.entries()) {
    const matches = original.rows.filter(
      (r) =>
        r.scenario === scenario &&
        r.order === order &&
        r.budget === budget &&
        r.plan === plan &&
        !r.robust,
    )
    assert.equal(matches.length, 1)
    const [reported] = matches
    const rms = series[i]
    assert.equal(mean(rms), reported.rms)
    assert.equal(Math.max(...rms), reported.worst)
    assert.equal(firstSeed + rms.indexOf(reported.worst), reported.worstSeed)
    // The geometric variance identity applies to mean squared vector
    // error, not the mean of the per-wafer square roots in the atlas.
    const squared = rms.map((v) => v * v)
    const observed = mean(squared)
    const predicted = 2 * 0.28 ** 2 * (scenario === 0 ? uniform : edge)
    const se = Math.sqrt(
      mean(squared.map((v) => (v - observed) ** 2)) / (squared.length - 1),
    )
    const z = (observed - predicted) / se
    assert(
      Math.abs(z) < 5,
      scenarios[scenario] +
        ' ' +
        plan +
        ' differs by ' +
        z +
        ' MC standard errors',
    )
    if (scenario === 2) assert(observed > 2 * 0.28 ** 2 * uniform)
    console.log(
      scenarios[scenario],
      plan,
      'predicted and observed nm²',
      predicted.toFixed(6),
      observed.toFixed(6),
      'MC standard errors',
      z.toFixed(3),
    )
  }
}
