import { gridRanking } from '../../apps/web/src/app/dashboard/research/filmGrid.ts'
import { reflectance } from '../../apps/web/src/app/dashboard/research/optics.ts'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import { createHash } from 'node:crypto'
const load = (name) =>
  fs.readFileSync(
    new URL(
      '../../services/analysis/app/research/atlas/' + name + '.json',
      import.meta.url,
    ),
  )
const raw = load('optics'),
  optics = JSON.parse(raw),
  grid = JSON.parse(load('film_grid'))
assert.equal(createHash('sha256').update(raw).digest('hex'), grid.source)
assert.throws(() => gridRanking(grid, 5, 1, 400))
let count = 0,
  interior = 0,
  maxError = 0
for (const cap of grid.angle_caps)
  for (const tol of grid.tolerances)
    for (const limit of grid.budgets) {
      const ranking = gridRanking(grid, cap, tol, limit)
      assert.equal(ranking.length, 20)
      for (const [i, row] of ranking.entries()) {
        const { design, films, nm, worst, angle, atWorst } = row
        assert.deepEqual(films, optics.designs[design].films)
        assert(nm[0] + nm[1] <= limit && nm.every((x) => x >= 10 && x <= 200))
        assert(angle <= cap && angle >= 0)
        assert(atWorst.every((x, j) => Math.abs(x - nm[j]) <= tol))
        assert(!i || ranking[i - 1].worst <= worst)
        const r = reflectance(optics, films, atWorst, angle)
        const mean = r.reduce((a, b) => a + b, 0) / r.length
        maxError = Math.max(maxError, Math.abs(mean - worst))
        assert(Math.abs(mean - worst) < 1e-9)
        if (
          angle % 10 !== 0 ||
          atWorst.some((x, j) => x !== nm[j] && Math.abs(x - nm[j]) !== tol)
        )
          interior++
        count++
      }
    }
console.log({ count, interior, maxError })
assert.equal(count, 6400)
