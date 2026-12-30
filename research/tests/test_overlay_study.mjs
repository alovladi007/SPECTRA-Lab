import assert from 'node:assert/strict'
import { targetBudgets } from '../../apps/web/src/app/dashboard/research/planComparison.ts'
import { readFileSync } from 'node:fs'
import { createHash } from 'node:crypto'
import {
  design,
  fit,
  width,
} from '../../apps/web/src/app/dashboard/research/wafer.ts'
import {
  trial,
  plans,
  budgets,
  radius,
  auditError,
  firstSeed,
} from '../../apps/web/src/app/dashboard/research/waferStudy.ts'

const study = JSON.parse(
  readFileSync('services/analysis/app/research/atlas/overlay_study.json'),
)
const ui = 'apps/web/src/app/dashboard/research/'
const hash = (file) =>
  createHash('sha256').update(readFileSync(file)).digest('hex')
// The report was generated with the frozen engine. Exercise today's design below.
assert.equal(study.engine, hash('research/tests/wafer_release/wafer.ts'))
assert.equal(study.generator, hash(ui + 'waferStudy.ts'))
assert.equal(study.analysis, hash('research/overlay_study.mjs'))
assert.equal(study.firstSeed, firstSeed)
assert.equal(study.n, 4096)
assert.equal(study.rows.length, 648)
const { rows, audit } = trial(firstSeed, 0)
assert.equal(rows.length, study.sites)
assert.equal(audit.length, study.audit)
assert.equal(
  new Set([...rows, ...audit].map(({ x, y }) => [x, y].join(','))).size,
  study.audit + study.sites,
)
assert.deepEqual(audit, trial(firstSeed, 2).audit)
assert.deepEqual(audit, trial(firstSeed, 3).audit)
assert.notDeepEqual(audit, trial(firstSeed, 1).audit)
assert.throws(() => trial(firstSeed, 4))
assert.throws(() => auditError(rows, { x: [], y: [] }))
const altered = rows.map((row, i) => ({ ...row, dx: 1000 * i, dy: -2000 * i }))
for (const order of [1, 2, 3]) {
  const anchors = design(rows, radius, order, width(order))
  for (const plan of plans) {
    const seq = design(rows, radius, order, 120, plan)
    assert.deepEqual(seq.slice(0, anchors.length), anchors)
    assert.deepEqual(seq, design(altered, radius, order, 120, plan))
    assert.equal(new Set(seq).size, 120)
    for (const n of budgets)
      assert.deepEqual(seq.slice(0, n), design(rows, radius, order, n, plan))
    if (plan === 'information') {
      assert.deepEqual(seq, design(rows, radius, order, 120))
      continue
    }
    for (
      let j = anchors.length;
      j < seq.length;
      j += plan === 'coverage' ? 1 : 2
    ) {
      const prior = seq.slice(0, j)
      const distances = rows.map(({ x, y }) =>
        Math.min(
          ...prior.map((i) => (x - rows[i].x) ** 2 + (y - rows[i].y) ** 2),
        ),
      )
      assert.equal(seq[j], distances.indexOf(Math.max(...distances)))
    }
  }
}
function evaluate(coeff, u, v) {
  // Horner form, independent of the generator's cached audit matrix.
  const [a, b, c, d = 0, e = 0, f = 0, g = 0, h = 0, i = 0, j = 0] = coeff
  return (
    a +
    u * (b + u * (d + u * g)) +
    v * (c + u * (e + u * h) + v * (f + u * i + v * j))
  )
}
for (const row of study.rows) {
  const { order, budget, plan, robust, scenario, worstSeed } = row
  const sample = trial(worstSeed, scenario)
  const indices = design(sample.rows, radius, order, budget, plan)
  const { coeff } = fit(
    indices.map((i) => sample.rows[i]),
    radius,
    order,
    robust,
  )
  const errors = sample.audit.map(({ x, y, dx, dy }) =>
    Math.hypot(
      dx - evaluate(coeff.x, x / radius, y / radius),
      dy - evaluate(coeff.y, x / radius, y / radius),
    ),
  )
  const rms = Math.sqrt(errors.reduce((s, v) => s + v * v, 0) / errors.length)
  const replay = auditError(sample.audit, coeff)
  assert(Math.abs(rms - row.worst) < 1e-9)
  assert(Math.abs(replay.rms - rms) < 1e-10)
  assert(Math.abs(replay.peak - Math.max(...errors)) < 1e-10)
}
console.log(
  'All 648 worst wafer replays, separate audit sites, selection geometry and budget prefixes verified.',
)

let checks = 0
for (const order of [1, 2, 3])
  for (const robust of [false, true])
    for (const plan of plans) {
      const rows = study.rows.filter(
        (r) => r.order === order && r.robust === robust && r.plan === plan,
      )
      for (const fields of [[0], [1], [2], [3], [0, 1, 2, 3]])
        for (const metric of ['rms', 'p95', 'peak95']) {
          const maxima = budgets.map((b) =>
            Math.max(
              ...rows
                .filter((r) => fields.includes(r.scenario) && r.budget === b)
                .map((r) => r[metric]),
            ),
          )
          for (const target of [...maxima, 0.0001, 100]) {
            const report = targetBudgets(
              [...rows].reverse(),
              metric,
              target,
              fields,
              budgets,
            )
            assert.deepEqual(
              report.series.map((r) => r.error),
              maxima,
            )
            assert.equal(
              report.first,
              budgets[maxima.findIndex((v) => v <= target)] ?? null,
            )
            let lastMiss = -1
            maxima.forEach((v, i) => {
              if (v > target) lastMiss = i
            })
            assert.equal(report.sustained, budgets[lastMiss + 1] ?? null)
            checks++
          }
        }
    }
const panel = study.rows.filter(
  (r) => r.order === 2 && r.robust && r.plan === 'coverage',
)
const bump = targetBudgets(panel, 'rms', 0.84, [1], budgets)
assert.equal(bump.first, 48)
assert.equal(bump.sustained, null)
for (const invalid of [0, NaN, Infinity, -1])
  assert.throws(() => targetBudgets(panel, 'rms', invalid, [1], budgets))
for (const invalid of [panel.slice(1), [...panel, panel[0]], study.rows])
  assert.throws(() => targetBudgets(invalid, 'rms', 1, [0, 1, 2, 3], budgets))
console.log(
  checks,
  'target screens verified, including nonmonotone error and exact boundaries',
)
