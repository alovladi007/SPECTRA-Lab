import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import {
  buildCalendar,
  pairedWindows,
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
      const control = data.profiles.find(
        (q) => q.span === p.span && q.cadence === p.cadence && q.delay === 0,
      )
      const base = replay(calendar, data, control, method, cap)
      const windows = pairedWindows(r, base)
      assert.equal(windows.length, study.folds.length)
      for (const w of windows) {
        const fold = study.folds[w.window]
        assert.equal(w.start, fold.start)
        assert.equal(w.end, fold.end)
        assert.equal(w.failures, fold.fail)
        assert.equal(w.reviews, Math.floor((fold.n * cap) / 100))
        assert.equal(w.delta, w.gained.length - w.lost.length)
        const outside = (report) =>
          report.days
            .filter((d) => d.window !== w.window)
            .reduce((sum, d) => sum + d.caught.length, 0)
        assert.equal(w.deltaWithoutWindow, outside(r) - outside(base))
        if (!p.delay || cap === 100 || !cap) {
          assert.equal(w.shared, w.reviews)
          assert.deepEqual([...w.gained, ...w.lost], [])
        }
      }
      if (
        p.cadence === 'window' &&
        !p.span &&
        p.delay === 7 &&
        method === 'linear' &&
        cap === 10
      ) {
        assert.deepEqual(
          windows.map((w) => w.delta),
          [0, -2, -1, -3],
        )
        assert.deepEqual(
          windows.map((w) => w.deltaWithoutWindow),
          [-6, -4, -5, -3],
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
const profile = data.profiles[0]
const inspect = (feedback, policy = profile) =>
  replay(calendar, feedback, policy, 'linear', 10)
assert.throws(() => inspect({ ...data, source: 'other' }), /source/)
assert.throws(() => inspect(data, { ...profile, delay: 28 }), /date/)
assert.throws(
  () =>
    inspect(data, {
      ...profile,
      rows: profile.rows.slice(1),
      anchors: profile.anchors.slice(1),
    }),
  /Incomplete/,
)
const corrupt = structuredClone(data)
const ids = corrupt.runs[profile.rows[0]][5][data.methods.indexOf('linear')]
ids.push(ids[0])
assert.throws(() => inspect(corrupt), /cohort/)
const baseline = inspect(data)
assert.throws(
  () => pairedWindows(baseline, { ...baseline, delay: 1 }),
  /control/,
)
assert.throws(
  () =>
    pairedWindows(baseline, {
      ...baseline,
      days: baseline.days.slice().reverse(),
    }),
  /dates/,
)
console.log(
  'Verified 1,134 paired inspection replays, window omissions and invalid input rejection',
)
