import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import {
  buildCalendar,
  replay,
  randomReview,
} from '../../apps/web/src/app/dashboard/research/inspection.ts'
const read = (key) =>
  JSON.parse(
    readFileSync(
      new URL(
        '../../services/analysis/app/research/atlas/' + key + '.json',
        import.meta.url,
      ),
    ),
  )
const study = read('secom'),
  data = read('secom_feedback'),
  calendar = buildCalendar(study)
assert.equal(data.profiles.length, 54)
const reference = randomReview([
  { n: 4, slots: 2, failed: [1, 2] },
  { n: 2, slots: 1, failed: [1] },
]).pmf
assert.equal(reference.length, 4)
reference.forEach((v, i) => assert(Math.abs(v - [1, 5, 5, 1][i] / 12) < 1e-12))
for (const p of data.profiles)
  for (const method of data.methods) {
    for (const cap of [0, 1, 10, 33, 50, 99, 100]) {
      const r = replay(calendar, data, p, method, cap)
      assert.equal(r.total, 1117)
      assert.equal(r.failures, 46)
      assert.equal(r.days.length, 51)
      assert.equal(
        r.reviewed,
        study.folds.reduce((s, f) => s + Math.floor((f.n * cap) / 100), 0),
      )
      assert.equal(new Set(r.days.flatMap((row) => row.queue)).size, r.reviewed)
      if (cap === 100) assert.equal(r.hits, 46)
      if (cap === 0) assert.equal(r.hits, 0)
      if (
        cap === 10 &&
        p.span === 0 &&
        method === 'linear' &&
        [0, 7].includes(p.delay)
      ) {
        assert.equal(
          r.hits,
          (p.delay === 0
            ? { window: 12, week: 8, day: 8 }
            : { window: 6, week: 9, day: 9 })[p.cadence],
        )
      }
      const random = randomReview(r.days)
      assert(Math.abs(random.pmf.reduce((s, v) => s + v, 0) - 1) < 1e-10)
      assert(
        Math.abs(
          random.pmf.reduce((s, v, i) => s + v * i, 0) - random.expected,
        ) < 1e-10,
      )
    }
  }
console.log(
  'Verified all 54 reporting policies, 3 methods and 7 review budgets',
)
