// Regenerate only the Sobol coordinates with SciPy. The optical calculation
// and the transformations to physical units are the independent browser path.
import { execFileSync } from 'node:child_process'
import { readFileSync } from 'node:fs'
import assert from 'node:assert/strict'
import { reflectance } from '../../apps/web/src/app/dashboard/research/optics.ts'

const load = (name) =>
  JSON.parse(
    readFileSync('services/analysis/app/research/atlas/' + name + '.json'),
  )
const optics = load('optics'),
  grid = load('film_grid'),
  study = load('film_process')
assert.deepEqual(study.modes, ['independent', 'together', 'opposite'])
assert.equal(study.n, 4096)
const draws = JSON.parse(
  execFileSync(process.env.PYTHON || 'python', [
    '-c',
    'import json,sys; from scipy.stats import qmc; print(json.dumps(qmc.Sobol(d=3, seed=int(sys.argv[1]), scramble=True).random_base2(12).tolist()))',
    String(study.seed),
  ]),
)
let cases = 0,
  largest = 0
for (const [d, record] of study.designs.entries()) {
  const seen = new Map()
  assert.deepEqual(record.films, grid.designs[d].films)
  for (const [i, errors] of record.rows.entries()) {
    const [top, bottom] = grid.designs[d].rows[i]
    const cap = grid.angle_caps[Math.floor(i / 40)]
    const tol = grid.tolerances[Math.floor(i / 4) % 10]
    for (const [mode, summary] of errors.entries()) {
      const key = JSON.stringify([top, bottom, cap, tol, tol ? mode : 0])
      if (seen.has(key)) {
        assert.deepEqual(summary, seen.get(key))
        continue
      }
      seen.set(key, summary)
      const [, , , peak, index] = summary
      const [a, x, y] = draws[index]
      const first = tol * (2 * x - 1)
      const second = [tol * (2 * y - 1), first, -first][mode]
      const band = reflectance(
        optics,
        record.films,
        [top + first, bottom + second],
        cap * a,
      )
      const delta = Math.abs(
        peak - band.reduce((a, b) => a + b, 0) / band.length,
      )
      assert(delta < 1e-9, record.films + ' ' + key + ' error ' + delta)
      largest = Math.max(largest, delta)
      cases++
    }
  }
  assert.equal(seen.size, record.simulations)
}
assert.equal(cases, 7832)
console.log(
  'Verified',
  cases,
  'continuous worst-case spectra. Maximum difference',
  largest,
)
