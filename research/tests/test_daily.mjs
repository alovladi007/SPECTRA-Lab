import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import fs from 'node:fs'
import {
  randomReference,
  dailyReview,
} from '../../apps/web/src/app/dashboard/research/dailyReview.ts'

const near = (a, b) => assert(Math.abs(a - b) < 1e-9, a + ' ≠ ' + b)
const sum = (xs) => xs.reduce((a, b) => a + b, 0)
function subsets(n, f, k) {
  const results = []
  for (let mask = 0; mask < 2 ** n; mask++) {
    const chosen = Array.from({ length: n }, (_, i) => i).filter(
      (i) => mask & (1 << i),
    )
    if (chosen.length === k) results.push(chosen.filter((i) => i < f).length)
  }
  return results
}
const a = subsets(6, 3, 2),
  b = subsets(5, 2, 3)
const events = a.flatMap((i) => b.map((j) => i + j))
const exact = randomReference([
  { size: 6, failures: 3, capacity: 2 },
  { size: 5, failures: 2, capacity: 3 },
])
for (let i = 0; i <= 4; i++)
  near(
    exact.distribution[i],
    events.filter((x) => x === i).length / events.length,
  )
assert.throws(() => randomReference([{ size: 4, failures: 3, capacity: 5 }]))
assert.deepEqual(
  randomReference([{ size: 5, failures: 4, capacity: 5 }]).distribution,
  [0, 0, 0, 0, 1],
)
assert.deepEqual(randomReference([]).distribution, [1])
const load = (name) =>
  fs.readFileSync(
    new URL(
      '../../services/analysis/app/research/atlas/' + name + '.json',
      import.meta.url,
    ),
  )
const raw = load('secom'),
  data = JSON.parse(raw)
const ranks = JSON.parse(load('secom_stability'))
assert.equal(ranks.study, createHash('sha256').update(raw).digest('hex'))
assert.throws(() => dailyReview(data, ranks, 'linear', -1))
assert.throws(() => dailyReview(data, { ...ranks, source: '' }, 'linear', 10))
for (let p = 0; p <= 100; p++) {
  let baseline
  for (const method of ranks.methods) {
    const r = dailyReview(data, ranks, method, p)
    if (!baseline) baseline = r.reference
    assert.deepEqual(r.reference, baseline)
    near(sum(r.reference.distribution), 1)
    near(r.reference.expected, sum(r.days.map((d) => d.expected)))
    assert.equal(
      r.reviews,
      sum(data.folds.map((f) => Math.floor((f.n * p) / 100))),
    )
    assert.equal(r.failures, 46)
    assert(r.found <= Math.min(r.reviews, r.failures))
    assert(
      r.refitQuantiles[0] <= r.refitQuantiles[1] &&
        r.refitQuantiles[1] <= r.refitQuantiles[2],
    )
    assert.equal(r.days.length, 51)
    for (const day of r.days) {
      const f = data.folds[day.window]
      assert(f.train_end < day.date && day.date >= f.start && day.date <= f.end)
      near(sum(day.rows.map((row) => row.frequency)), day.capacity)
      assert.equal(day.rows.filter((row) => row.inspect).length, day.capacity)
      assert(
        day.rows.every(
          (row, i) =>
            row.rank === i + 1 &&
            row.frequency >= 0 &&
            row.frequency <= 1 &&
            (i === 0 ||
              row.score < day.rows[i - 1].score ||
              (row.score === day.rows[i - 1].score &&
                row.id > day.rows[i - 1].id)),
        ),
      )
    }
    if (p === 0 || p === 100) {
      assert.equal(r.expectedOverlap, p === 100 ? 1 : null)
      assert.equal(r.meanRefitHits, r.found)
      assert.deepEqual(r.refitQuantiles, [r.found, r.found, r.found])
    }
    if (p === 10)
      console.log({
        method,
        found: r.found,
        random: r.reference.expected,
        low: r.reference.low,
        high: r.reference.high,
        mean: r.meanRefitHits,
        range: r.refitQuantiles,
        overlap: r.expectedOverlap,
      })
  }
}
import {
  buildCalendar,
  replay,
  randomReview,
} from '../../apps/web/src/app/dashboard/research/inspection.ts'
const feedback = JSON.parse(load('secom_feedback'))
const calendar = buildCalendar(data)
assert.equal(feedback.profiles.length, 54)
for (const model of ranks.methods) {
  for (const budget of [0, 1, 10, 25, 59, 100]) {
    const base = dailyReview(data, ranks, model, budget)
    for (const profile of feedback.profiles) {
      const f = replay(calendar, feedback, profile, model, budget)
      assert.equal(f.reviewed, base.reviews)
      assert.equal(f.days.length, 51)
      assert.equal(f.failures, 46)
      const random = randomReview(f.days)
      random.pmf.forEach((v, i) => near(v, base.reference.distribution[i] ?? 0))
      if (
        budget === 100 ||
        budget === 0 ||
        (!profile.delay && !profile.span && profile.cadence === 'window')
      )
        assert.equal(f.hits, base.found)
      for (const [i, d] of f.days.entries()) {
        const gap = (a, b) => (Date.parse(a) - Date.parse(b)) / 86400000
        assert(gap(d.anchor, d.last) > profile.delay && d.anchor <= d.date)
        if (profile.span)
          assert(gap(d.anchor, d.first) <= profile.span + profile.delay)
        assert.equal(d.date, base.days[i].date)
        assert.equal(d.queue.length, base.days[i].capacity)
        if (!profile.delay && !profile.span && profile.cadence === 'window')
          assert.deepEqual(
            d.queue,
            base.days[i].rows.filter((v) => v.inspect).map((v) => v.id),
          )
      }
    }
  }
}
