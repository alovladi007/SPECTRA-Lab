import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import {
  driftRanking,
  gridRanking,
  recheck,
} from '../../apps/web/src/app/dashboard/research/filmGrid.ts'

const load = (k) =>
  JSON.parse(
    readFileSync('services/analysis/app/research/atlas/' + k + '.json'),
  )
const grid = load('film_grid'),
  processStudy = load('film_process'),
  confirmation = load('film_confirmation')
assert.equal(confirmation.cases.length, 83)
assert.equal(confirmation.n, 4096)
assert.equal(new Set([...confirmation.seeds, processStudy.seed]).size, 33)
assert.equal(confirmation.spectra, 18874368)
let changed = 0,
  higher = 0,
  lower = 0,
  tied = 0,
  total = 0
for (const cap of grid.angle_caps)
  for (const tol of grid.tolerances)
    for (const limit of grid.budgets) {
      const candidates = gridRanking(grid, cap, tol, limit)
      assert.throws(() => driftRanking(candidates, processStudy, -1))
      for (let t = 0; t < processStudy.limits.length; t++) {
        total++
        const ordered = driftRanking(candidates, processStudy, t)
        const byMinimum = candidates.map((row) =>
          Math.min(
            ...processStudy.designs[row.design].rows[row.index].map(
              (r) => r[t + 5],
            ),
          ),
        )
        const optimum = byMinimum.indexOf(Math.max(...byMinimum))
        assert.equal(ordered[0].design, candidates[optimum].design)
        for (const [i, row] of ordered.entries()) {
          assert.equal(
            row.minimum,
            byMinimum[row.gridRank - 1] / processStudy.n,
          )
          assert(i === 0 || row.minimum <= ordered[i - 1].minimum)
          if (i > 0 && row.minimum === ordered[i - 1].minimum)
            assert(row.gridRank > ordered[i - 1].gridRank)
        }
        const pair = recheck(ordered, confirmation, t)
        if (optimum === 0) {
          assert.equal(pair, null)
          continue
        }
        changed++
        const raw = confirmation.cases.find(
          (r) => r[0] === ordered[0].index && r[1] === t,
        )
        assert.equal(pair.base.design, raw[2])
        assert.equal(pair.target.design, raw[3])
        for (const [i, design] of [pair.original, pair.alternative].entries()) {
          const runs = raw[4 + i]
          const share = [0, 1, 2].map(
            (j) => runs.reduce((s, r) => s + r[j] / 4096, 0) / 32,
          )
          assert.deepEqual(share, design.byMode)
          assert.equal(design.minimum, Math.min(...share))
          if (!tol) assert.equal(new Set(share).size, 1)
        }
        if (pair.gain > 0) higher++
        else if (pair.gain < 0) lower++
        else tied++
        assert.equal(
          pair.positive,
          raw[4].filter((r, i) => Math.min(...raw[5][i]) > Math.min(...r))
            .length,
        )
        if (ordered[0].index === 247 && t === 2) {
          console.log(
            '60 degrees, 1 nm, 4 percent',
            pair.base.films,
            pair.target.films,
            pair.original.minimum,
            pair.alternative.minimum,
            pair.gain,
            pair.positive,
          )
          assert.throws(() =>
            recheck(ordered, { ...confirmation, cases: [] }, t),
          )
        }
      }
    }
assert.equal(total, 4160)
assert.equal(changed, confirmation.cases.length)
console.log({ total, changed, higher, lower, tied })
