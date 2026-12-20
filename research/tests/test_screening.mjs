import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import {
  ranking,
  boundary,
  pairedList,
} from '../../apps/web/src/app/dashboard/research/screening.ts'
import { predict } from '../../apps/web/src/app/dashboard/research/crystal.ts'

const load = (key) =>
  JSON.parse(
    readFileSync(
      new URL(
        '../../services/analysis/app/research/atlas/' + key + '.json',
        import.meta.url,
      ),
    ),
  )
const data = load('screening')
const networks = load('ensemble')
const rows = data.rows
assert.equal(rows.length, 2048)
assert.equal(new Set(rows.map((r) => r.id)).size, 2048)
assert.equal(new Set(rows.map((r) => r.system)).size, 1823)
assert.equal(rows.filter((r) => r.target === 1).length, 156)
assert.equal(rows.filter((r) => r.formula.includes('(')).length, 230)
for (const r of rows) {
  assert.equal(r.target, Number(r.gap >= 0.5))
  assert.ok(predict(networks, r.composition, r.sg))
}
const methods = data.methods.map((_, i) => ranking(data, i))
assert.equal(methods.length, 6)
const reports = load('gap')
for (const [i, m] of methods.entries()) {
  const model = reports[Math.floor(i / 3)]
  const metric = model[['lora', 'ngram', 'baseline'][i % 3]]
  assert.ok(
    Math.abs(boundary(m, 204).precision - metric.precision_at_10pct) < 1e-12,
  )
  assert.equal(m.hits[2048], 156)
  assert.equal(m.curve.length, 314)
  for (let j = 0; j < rows.length; j++) {
    const pos = m.order[j]
    assert.equal(m.rank[pos], j + 1)
    if (j > 0) {
      const prev = m.order[j - 1]
      assert.ok(
        m.values[prev] > m.values[pos] ||
          (m.values[prev] === m.values[pos] && prev < pos),
      )
    }
  }
  // Independent bounds for every capacity. Resolve all ties with negatives
  // first, then with positives first, preserving strict score order.
  const extreme = (sign) => {
    const order = rows
      .slice()
      .sort((a, b) => b.scores[i] - a.scores[i] || sign * (a.target - b.target))
    let n = 0
    return order.map((r) => (n += r.target))
  }
  const low = extreme(1),
    high = extreme(-1)
  for (let k = 1; k <= rows.length; k++) {
    const b = boundary(m, k)
    assert.equal(b.fewest, low[k - 1])
    assert.equal(b.most, high[k - 1])
    assert.ok(b.hits >= b.fewest && b.hits <= b.most)
    assert.ok(b.mean >= b.fewest && b.mean <= b.most)
  }
}
for (const a of methods)
  for (const b of methods)
    for (const k of [1, 20, 204, 512, 2047, 2048]) {
      const result = pairedList(data, a, b, k)
      assert.equal(result.onlyAHits - result.onlyBHits, result.difference)
      const selected = (which) =>
        new Set(result.list.filter((r) => r[which] <= k).map((r) => r.id))
      const left = selected('rankA'),
        right = selected('rankB')
      assert.equal(left.size, k)
      assert.equal(right.size, k)
      assert.equal(
        [...left].filter((id) => right.has(id)).length,
        result.overlap,
      )
      assert.equal(
        result.list.filter((r) => r.selection === 'Neither').length,
        2048 - 2 * k + result.overlap,
      )
    }
const p = pairedList(data, methods[0], methods[1], 204)
assert.deepEqual(
  [p.overlap, p.sharedHits, p.onlyAHits, p.onlyBHits],
  [141, 82, 12, 24],
)
assert.deepEqual(
  [p.first.slots, p.first.group, p.first.fewest, p.first.most, p.first.mean],
  [1, 8, 94, 95, 94.375],
)
for (const n of [0, -1, 3.2, 2049, NaN])
  assert.throws(() => boundary(methods[0], n), RangeError)
assert.throws(() => ranking(data, 6), RangeError)
assert.throws(
  () => ranking({ methods: ['bad'], rows: [{ scores: [NaN] }] }, 0),
  RangeError,
)
console.log(
  'Verified 12,288 screening cutoffs, 216 paired comparisons and 2,048 candidate inputs',
)
