import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { readFileSync, writeFileSync } from 'node:fs'
import {
  infer,
  review,
  reviewPacket,
} from '../../apps/web/src/app/dashboard/research/phaseModel.ts'
const read = (name) =>
  JSON.parse(
    readFileSync(
      new URL(
        '../../services/analysis/app/research/atlas/' + name + '.json',
        import.meta.url,
      ),
    ),
  )
const data = read('phase_triage'),
  credit = read('phase_risk').credit
const close = (a, b) =>
  assert(Math.abs(a - b) < 1e-11, a + ' differs from ' + b)
const seen = new Set()
const rows = data.ranking
assert.equal(rows.length, 1957)
assert.equal(new Set(rows.map((r) => r.system)).size, 1525)
assert.equal(
  Object.values(data.splits).reduce((n, p) => n + p.n, 0) +
    data.excluded.minimumFails +
    data.excluded.tiedMinimum,
  24865,
)
for (const row of rows) {
  assert(!seen.has(row.key))
  seen.add(row.key)
  assert.equal(
    createHash('sha256').update(row.system).digest().readUInt32BE(0) % 10,
    0,
  )
  assert.equal(row.key.match(/[A-Z][a-z]?/g).join('-'), row.system)
  const score = infer(data, row).score
  close(score, row.score)
  assert(row.hits > 0 && row.n > 1)
  assert.equal(row.observed, Number(row.hits < row.n))
  const [id, sg, e, gap, direct, hull] = row.witness
  assert(id !== row.id && sg >= 1 && sg <= 230)
  assert(e > row.anchor[0] && e - row.anchor[0] <= 0.05 + 1e-12)
  assert.equal(
    Number(
      gap < 0.5 ||
        gap > 3 ||
        direct < gap ||
        direct - gap > 0.05 + 1e-10 ||
        hull < 0 ||
        hull > 0.05,
    ),
    row.observed,
  )
}
for (const [key, f] of [
  ['model', (r) => r.score],
  ['spaceGroup', (r) => r.prior],
  ['constant', () => data.splits.train.positive / data.splits.train.n],
]) {
  close(
    rows.reduce((acc, r) => acc + (r.observed - f(r)) ** 2, 0) / rows.length,
    data.metrics[key].brier,
  )
}
let cursor = 0
for (const group of data.deciles) {
  const subset = rows.slice(cursor, cursor + group.n)
  assert.equal(
    subset.reduce((s, r) => s + r.observed, 0),
    group.positive,
  )
  close(subset.reduce((s, r) => s + r.score, 0) / group.n, group.mean)
  cursor += group.n
}
assert.equal(cursor, rows.length)
for (const n of [1, 20, 196, 500, rows.length]) {
  const r = review(data, n)
  assert.equal(r.hits, r.model.filter((row) => row.observed).length)
  assert.equal(r.prior.length, n)
  assert(r.sharedHits <= r.hits && r.sharedHits <= r.priorHits)
  assert.equal(reviewPacket(data, n, n, credit).selected.id, rows[n - 1].id)
}
assert.throws(() => review(data, 0))
assert.throws(() => reviewPacket(data, 20, 21, credit))
assert.throws(() => infer(data, { ...rows[0], sg: 231 }))
const report = reviewPacket(data, 196, 1, credit)
if (process.argv[2]) writeFileSync(process.argv[2], JSON.stringify(report))
console.log({
  scores: rows.length,
  hits: report.result.hits,
  prior: report.result.priorHits,
  shared: report.result.shared,
})
for (const n of [1, 196, 300, rows.length]) {
  const r = review(data, n)
  for (const [t, hits] of [
    [r.modelBoundary, r.hits],
    [r.priorBoundary, r.priorHits],
  ]) {
    assert(t.low <= hits && hits <= t.high)
    assert(t.low <= t.expected && t.expected <= t.high)
    assert(t.slots <= t.tied)
  }
}
assert.equal(report.result.priorBoundary.low, 136)
assert.equal(report.result.priorBoundary.high, 142)
