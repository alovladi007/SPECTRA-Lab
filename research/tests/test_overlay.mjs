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
