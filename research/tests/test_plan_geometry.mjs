import assert from 'node:assert/strict'
import {
  planGeometry,
  benchmark,
  fit,
} from '../../apps/web/src/app/dashboard/research/wafer.ts'
import {
  fixedAudit,
  lockAudit,
} from '../../apps/web/src/app/dashboard/research/waferAudit.ts'
import * as engine from '../../apps/web/src/app/dashboard/research/wafer.ts'
import { plans } from '../../apps/web/src/app/dashboard/research/waferStudy.ts'

const close = (a, b) => assert(Math.abs(a - b) < 1e-9, a + ' vs ' + b)
const mark = (x, y) => ({ x, y, dx: 0, dy: 0 })
const pairs = [
  mark(20, 20),
  mark(20, -20),
  mark(-20, 20),
  mark(-20, -20),
  mark(40, 0),
  mark(-40, 0),
]
const center = mark(0, 0)
const plane = planGeometry(pairs, [center], 100, 1)
close(plane.full.pooled, 1 / Math.sqrt(6))
close(plane.sites[0].factor, plane.full.pooled)
const thin = [mark(-20, 0), mark(-10, 0), mark(10, 0), mark(20, 0), mark(0, 20)]
const edge = planGeometry(thin, [mark(0, -50)], 100, 1)
assert.equal(edge.omissions[4].after, null)
assert.equal(edge.omissions.filter((r) => r.after).length, 4)
assert.throws(() => planGeometry(thin, [], 100, 1))
for (const mark of [thin[0], { x: NaN, y: 0 }, { x: 120, y: 0 }]) {
  assert.throws(() => planGeometry(thin, [mark], 100, 1), /positions/)
}

// Accumulate the response at the origin to unit perturbations in each input.
for (const order of [1, 2, 3]) {
  const train = benchmark().filter((r) => r.x || r.y)
  const sample = train.filter((_, i) => i % 5 === 0)
  const report = planGeometry(sample, [center], 150, order)
  const sum = sample.reduce((total, _, i) => {
    const rows = sample.map((r, j) => ({ ...r, dx: Number(i === j), dy: 0 }))
    return total + fit(rows, 150, order, false).coeff.x[0] ** 2
  }, 0)
  close(report.sites[0].factor, Math.sqrt(sum))
}
const rows = benchmark()
const report = fixedAudit(rows, 150, 3, true, 317, plans, [14, 36, 120], engine)
for (const strategy of plans)
  for (const n of [14, 36, 120]) {
    const locked = lockAudit(rows, report, strategy, n, 1)
    const before = JSON.stringify(locked)
    const { training, reserved } = locked
    const result = planGeometry(training, reserved, 150, 3)
    assert.equal(JSON.stringify(locked), before)
    assert.equal(result.omissions.length, n)
    assert.equal(result.sites.length, 42)
    const erase = (r) => mark(r.x, r.y)
    assert.deepEqual(
      planGeometry(training.map(erase), reserved.map(erase), 150, 3),
      result,
    )
    for (const row of result.omissions)
      if (row.after) {
        assert(row.after.pooled >= result.full.pooled - 1e-10)
        assert(row.after.peak >= result.full.peak - 1e-10)
      }
  }
console.log(
  'Verified unit responses, a rank-losing omission, offset independence and nine locked designs',
)
