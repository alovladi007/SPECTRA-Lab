import assert from 'node:assert/strict'
import * as engine from '../../apps/web/src/app/dashboard/research/wafer.ts'
import {
  fixedAudit,
  lockAudit,
  confirmWafers,
} from '../../apps/web/src/app/dashboard/research/waferAudit.ts'
import { plans } from '../../apps/web/src/app/dashboard/research/waferStudy.ts'

const close = (x, y) => assert(Math.abs(x - y) < 1e-9, x + ' vs ' + y)
const run = (p, ...batch) => confirmWafers(p, batch, engine)
let tested = 0
for (const radius of [100, 150])
  for (const order of [1, 2, 3])
    for (const robust of [false, true]) {
      const reference = engine
        .benchmark()
        .map(({ x, y }) => ({
          x: (x * radius) / 150,
          y: (y * radius) / 150,
          dx: 1 + x / 50,
          dy: 2 - y / 75,
        }))
      const shifted = reference
        .map((r) => ({ ...r, dx: r.dx + 3, dy: r.dy - 4 }))
        .reverse()
      const report = fixedAudit(
        reference,
        radius,
        order,
        robust,
        413,
        plans,
        [14, 36, 120],
        engine,
      )
      for (const strategy of plans)
        for (const budget of report.sizes) {
          const p = lockAudit(reference, report, strategy, budget, 0.25)
          const reserved = new Set(p.reserved.map((r) => [r.x, r.y].join()))
          const perturbed = shifted.map((r) =>
            reserved.has([r.x, r.y].join()) ? { ...r, dy: r.dy + 1 } : r,
          )
          const batch = run(p, shifted, perturbed)
          const [a, b] = batch.results
          close(a.refit.rms, 0)
          close(a.transfer.rms, 5)
          close(a.transfer.biasX, 3)
          close(a.transfer.biasY, -4)
          close(a.change, -5)
          close(b.refit.rms, 1)
          close(b.transfer.rms, Math.sqrt(18))
          close(b.refit.biasY, 1)
          close(b.refit.p95, 1)
          close(batch.meanChange, (-4 - Math.sqrt(18)) / 2)
          assert.deepEqual(a.coeff, b.coeff)
          assert.equal(a.refit.n, p.reserved.length)
          assert.equal(batch.withinLimit, 1)
          assert.equal(batch.worstWafer, 2)
          assert.equal(a.ignored, reference.length - budget - reserved.size)
          assert.deepEqual(run(p, [...shifted].reverse()).results[0], a)
          const sparse = run(p, a.rows).results[0]
          assert.deepEqual(sparse.refit, a.refit)
          assert.equal(sparse.ignored, 0)
          assert.equal(
            run({ ...p, limit: b.refit.rms }, perturbed).withinLimit,
            1,
          )
          tested++
        }
    }
const rows = engine.benchmark()
const report = fixedAudit(rows, 150, 3, true, 413, plans, [36], engine)
const p = lockAudit(rows, report, 'information', 36, 3)
const w = engine.benchmark(414)
assert.throws(() => lockAudit(rows, report, 'information', 35, 3), /feasible/)
for (const bad of [0, -1, NaN, Infinity])
  assert.throws(() => lockAudit(rows, report, 'information', 36, bad), /limit/)
assert.throws(() => run(p), /32/)
assert.throws(() => run(p, ...Array(33).fill(w)), /32/)
assert.throws(() => run(p, [...rows].reverse()), /reference/)
assert.throws(() => run(p, w, [...w].reverse()), /wafer 1/)
assert.throws(() => run(p, [...w, w[0]]), /Repeated/)
assert.throws(() => run(p, [...w, { ...w[0], x: NaN }]), /coordinates/)
for (const missing of [p.training[0], p.reserved[0]]) {
  const short = w.filter((r) => r.x !== missing.x || r.y !== missing.y)
  assert.throws(() => run(p, short), /Missing required/)
  assert.throws(
    () => run(p, [...short, { ...missing, x: missing.x + 1e-8 }]),
    /Missing required/,
  )
}
const before = JSON.stringify(p)
rows[0].dx = 9000
report.results[0].coeff.x[0] = 9000
assert.equal(JSON.stringify(p), before)
const full = run(
  p,
  ...Array.from({ length: 32 }, (_, i) => engine.benchmark(500 + i)),
)
assert.equal(full.results.length, 32)
console.log(
  tested,
  'protocols verified on paired test wafers, plus a 32-wafer batch and rejection checks.',
)
