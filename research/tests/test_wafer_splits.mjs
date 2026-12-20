import assert from 'node:assert/strict'
import * as engine from '../../apps/web/src/app/dashboard/research/wafer.ts'
import {
  auditSeeds,
  compareSplits,
  summarizeSplits,
  fixedAudit,
} from '../../apps/web/src/app/dashboard/research/waferAudit.ts'
import {
  plans,
  budgets,
} from '../../apps/web/src/app/dashboard/research/waferStudy.ts'
const rows = engine.benchmark()
const run = (marks, order, robust, budget) =>
  compareSplits(marks, 150, order, robust, budget, plans, engine)
const expected = [
  [42, 6, 8, 7, 8],
  [6, 42, 7, 11, 9],
  [8, 7, 42, 6, 10],
  [7, 11, 6, 42, 11],
  [8, 9, 10, 11, 42],
]
assert.deepEqual(auditSeeds, [413, 701391, 2026, 317, 8197])
for (const [order, robust, budget] of [
  [1, false, 14],
  [2, true, 60],
  [3, true, 36],
  [3, false, 120],
]) {
  const report = run(rows, order, robust, budget)
  const reversed = run([...rows].reverse(), order, robust, budget)
  assert.equal(report.unique, 138)
  assert.deepEqual(report.overlap, expected)
  for (const [i, split] of report.splits.entries()) {
    const full = fixedAudit(
      rows,
      150,
      order,
      robust,
      auditSeeds[i],
      plans,
      budgets,
      engine,
    )
    assert.deepEqual(
      split.results,
      full.results.filter((r) => r.budget === budget),
    )
    for (const r of split.results) {
      assert.equal(r.selection.length, budget)
      assert(!split.audit.some(({ index }) => r.selection.includes(index)))
    }
  }
  for (const metric of ['rms', 'p95', 'peak']) {
    const scores = summarizeSplits(report, metric)
    assert.deepEqual(scores, summarizeSplits(reversed, metric))
    assert.equal(scores.leastShared, 6)
    assert.equal(scores.mostShared, 11)
    for (const summary of scores.summary) {
      const values = report.splits.map(
        (s) => s.results.find((r) => r.strategy === summary.strategy)[metric],
      )
      assert.equal(summary.mean, values.reduce((sum, n) => sum + n, 0) / 5)
      assert.equal(summary.min, Math.min(...values))
      assert.equal(summary.max, Math.max(...values))
      assert.equal(
        summary.wins,
        report.splits.filter((s, j) =>
          s.results.every((r) => r[metric] >= values[j]),
        ).length,
      )
    }
  }
}
const zero = run(
  rows.map((r) => ({ ...r, dx: 0, dy: 0 })),
  3,
  true,
  36,
)
assert.deepEqual(
  summarizeSplits(zero, 'rms').summary.map((s) => s.wins),
  [5, 5, 5],
)
console.log(
  'Verified 60 fit comparisons, all three audit metrics, overlap, input order and exact ties',
)
