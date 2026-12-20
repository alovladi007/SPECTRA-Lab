import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import {
  buildCalendar,
  replay,
  capacitySteps,
} from '../../apps/web/src/app/dashboard/research/inspection.ts'

const read = (k) =>
  JSON.parse(
    readFileSync('services/analysis/app/research/atlas/' + k + '.json'),
  )
const calendar = buildCalendar(read('secom')),
  feedback = read('secom_feedback')
let count = 0,
  declines = 0
for (const policy of feedback.profiles)
  for (const method of feedback.methods) {
    const run = (capacity) =>
      replay(calendar, feedback, policy, method, capacity)
    const full = run(100)
    const steps = capacitySteps(full)
    // Explicitly construct success-first and failure-first queues from the
    // original cohort labels. Use the full forward fold for the pooled bound.
    const sorted = (ids) => ids.map((id) => calendar.labels.get(id)).sort()
    const countHits = (labels, n) =>
      labels.slice(0, n).reduce((sum, y) => sum + y, 0)
    const daily = full.days.map((d) => sorted(d.queue))
    const pooled = calendar.folds.map((fold) =>
      sorted(fold.ranked.linear.map(([id]) => id)).reverse(),
    )
    assert.throws(() => capacitySteps(run(99)), /Complete/)
    assert.equal(steps.length, 100)
    let earlier = new Set(),
      priorHits = 0
    for (const s of steps) {
      const actual = run(s.capacity)
      const ids = new Set(actual.days.flatMap((d) => d.queue))
      const gained = [],
        lost = []
      for (const day of actual.days)
        for (const id of day.failed) {
          if (ids.has(id) && !earlier.has(id))
            gained.push({ date: day.date, id })
          if (!ids.has(id) && earlier.has(id)) lost.push({ date: day.date, id })
        }
      let min = 0,
        max = 0
      for (const [i, day] of actual.days.entries()) {
        const low = countHits(daily[i], day.slots)
        const high = countHits([...daily[i]].reverse(), day.slots)
        assert.equal(low, day.minimumHits)
        assert.equal(high, day.maximumHits)
        assert(low <= day.caught.length && day.caught.length <= high)
        min += low
        max += high
      }
      const pooledMax = pooled.reduce(
        (sum, a) =>
          sum + countHits(a, Math.floor((a.length * s.capacity) / 100)),
        0,
      )
      assert.equal(min, s.minimumHits)
      assert.equal(max, s.maximumHits)
      assert.equal(pooledMax, s.windowMaximum)
      assert.equal(s.missedAtWindowLimit, actual.failures - pooledMax)
      assert.equal(s.missedFromDailyLimits, pooledMax - max)
      assert.equal(s.missedWithinDailyQueues, max - actual.hits)
      assert(
        actual.hits <= max && max <= pooledMax && pooledMax <= actual.failures,
      )
      assert(s.expected + 1e-9 >= min && s.expected - 1e-9 <= max)
      assert.equal(s.reviewed, actual.reviewed)
      assert.equal(s.hits, actual.hits)
      assert.equal(s.delta, s.hits - priorHits)
      assert.deepEqual(s.gained, gained)
      assert.deepEqual(s.lost, lost)
      assert.equal(s.added, [...ids].filter((i) => !earlier.has(i)).length)
      assert.equal(s.removed, [...earlier].filter((i) => !ids.has(i)).length)
      assert(
        Math.abs(
          s.expected -
            actual.days.reduce(
              (sum, d) => sum + (d.failed.length * d.slots) / d.n,
              0,
            ),
        ) < 1e-9,
      )
      assert(ids.size >= earlier.size)
      if (s.delta < 0) {
        declines++
        assert(s.removed > 0)
      }
      earlier = ids
      priorHits = s.hits
      count++
    }
    assert.equal(priorHits, 46)
    if (
      method === 'linear' &&
      policy.cadence === 'window' &&
      policy.delay === 7 &&
      !policy.span
    ) {
      assert.deepEqual(
        [1, 5, 10, 12, 13, 100].map((c) => {
          const r = steps[c - 1]
          return [r.hits, r.maximumHits, r.windowMaximum]
        }),
        [
          [2, 5, 10],
          [2, 27, 42],
          [6, 38, 46],
          [7, 42, 46],
          [6, 41, 46],
          [46, 46, 46],
        ],
      )
      console.log(
        'Default declines',
        steps.filter((s) => s.delta < 0).map((s) => s.capacity),
        steps.find((s) => s.delta < 0),
      )
    }
  }
console.log({ count, declines })
