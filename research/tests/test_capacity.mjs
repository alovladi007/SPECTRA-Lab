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
    const steps = capacitySteps(run(100))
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
    )
      console.log(
        'Default declines',
        steps.filter((s) => s.delta < 0).map((s) => s.capacity),
        steps.find((s) => s.delta < 0),
      )
  }
console.log({ count, declines })
