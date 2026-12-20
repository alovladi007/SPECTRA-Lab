import assert from 'node:assert/strict'
import * as engine from '../../apps/web/src/app/dashboard/research/wafer.ts'
import {
  plans,
  budgets,
} from '../../apps/web/src/app/dashboard/research/waferStudy.ts'
import {
  fixedAudit,
  reserveSites,
} from '../../apps/web/src/app/dashboard/research/waferAudit.ts'
const rows = engine.benchmark()
const run = (input, order, robust, seed = 413, radius = 150) =>
  fixedAudit(input, radius, order, robust, seed, plans, budgets, engine)
const close = (a, b) => assert(Math.abs(a - b) < 1e-9, a + ' vs ' + b)
function evaluate({ x, y }, c, radius) {
  const u = x / radius,
    v = y / radius
  const [a, b, d, e = 0, f = 0, g = 0, h = 0, i = 0, j = 0, k = 0] = c
  return (
    a +
    u * (b + u * (e + u * h)) +
    v * (d + u * (f + u * i) + v * (g + u * j + v * k))
  )
}
let tested = 0
for (const order of [1, 2, 3])
  for (const robust of [false, true])
    for (const seed of [413, 701391, 2026, 317, 8197]) {
      const report = run(rows, order, robust, seed)
      const ids = report.audit.map((s) => s.index)
      assert.equal(new Set(ids.concat(report.candidates)).size, rows.length)
      assert.equal(ids.length + report.candidates.length, rows.length)
      assert.equal(new Set(report.audit.map((s) => s.sector)).size, 6)
      assert.deepEqual(report.sizes, budgets)
      assert.equal(report.results.length, 27)
      for (const r of report.results) {
        tested++
        assert.equal(r.n, ids.length)
        assert.equal(r.selection.length, r.budget)
        assert.equal(new Set(r.selection).size, r.budget)
        assert(r.selection.every((i) => !ids.includes(i)))
        assert.deepEqual(
          r.residuals.map((v) => v.index),
          ids,
        )
        const prefix = report.results.find(
          (v) => v.strategy === r.strategy && v.budget === 120,
        )
        assert.deepEqual(r.selection, prefix.selection.slice(0, r.budget))
        const errors = r.residuals
          .map((v) => {
            const m = rows[v.index]
            close(m.dx - evaluate(m, r.coeff.x, 150), v.dx)
            close(m.dy - evaluate(m, r.coeff.y, 150), v.dy)
            return Math.hypot(v.dx, v.dy)
          })
          .sort((a, b) => a - b)
        close(r.peak, errors.at(-1))
        close(r.p95, errors[Math.ceil(0.95 * ids.length) - 1])
        close(r.rms, Math.hypot(...errors) / ids.length ** 0.5)
        close(
          r.sectors.reduce((s, v) => s + v.n * v.rms ** 2, 0),
          r.n * r.rms ** 2,
        )
        for (const [key, metric] of [
          ['dx', 'biasX'],
          ['dy', 'biasY'],
        ])
          close(
            r[metric],
            r.residuals.reduce((s, v) => s + v[key], 0) / ids.length,
          )
      }
    }
const base = run(rows, 3, true)
const changed = structuredClone(rows)
for (const { index } of base.audit) changed[index].dx += 400
const altered = run(changed, 3, true)
const reversed = run([...rows].reverse(), 3, true)
for (const [i, r] of base.results.entries()) {
  assert.deepEqual(r.selection, altered.results[i].selection)
  assert.deepEqual(r.coeff, altered.results[i].coeff)
  close(altered.results[i].biasX - r.biasX, 400)
  assert.deepEqual(r.coeff, reversed.results[i].coeff)
  close(r.rms, reversed.results[i].rms)
}
const exact = Array.from({ length: 24 }, (_, i) => {
  const t = ((i + 0.5) * Math.PI) / 12,
    a = i % 2 ? 45 : 80
  const x = a * Math.cos(t),
    y = a * Math.sin(t)
  return { x, y, dx: 1 + x / 50 - y / 30, dy: 3 + x / 70 + y / 20 }
})
const small = run(exact, 1, false, 413, 100)
assert.deepEqual(small.sizes, [14])
assert.equal(small.audit.length, 6)
assert(small.results.every((v) => v.peak < 1e-10))
assert.throws(() => reserveSites(rows.slice(0, 20), 3), /sector/)
assert.throws(() => reserveSites([...rows, rows[0]], 3), /unique/)
assert.throws(() => run(rows, 1, false, 413, 100), /measurements/)
assert.throws(() => run(rows, 3, true, -1), /seed/)
console.log(
  tested,
  'fits checked, with withheld perturbation, row-order and 200 mm controls',
)
console.log(
  base.audit.length,
  base.results.filter((r) => r.budget === 36).map((r) => [r.strategy, r.rms]),
)
