import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import {
  compareCohorts,
  population,
} from '../../apps/web/src/app/dashboard/research/families.ts'
const study = JSON.parse(
  readFileSync('services/analysis/app/research/atlas/family_study.json'),
)
const near = (x, y) => assert(Math.abs(x - y) < 1e-12)
let total = 0,
  empty = 0
for (const energy of study.windows)
  for (const spread of study.spreads)
    for (const bin of [-1, ...study.bins.keys()])
      for (const positive of [true, false])
        for (const same of [true, false]) {
          const r = compareCohorts(study, energy, spread, bin, positive, same)
          const group = (scope) =>
            population(study, scope, bin, spread).series.find(
              (row) => row.window === energy,
            )
          const n = positive ? 'positive' : 'compared',
            hit = same ? 'sameGroup' : 'changed'
          assert.equal(r.linked.n, group('linked')[n])
          assert.equal(r.linked.changed, group('linked')[hit])
          assert.equal(r.linked.n + r.unlinked.n, group('all')[n])
          assert.equal(r.linked.changed + r.unlinked.changed, group('all')[hit])
          const usable = r.strata.filter(
            (g) => g.linked.n > 0 && g.unlinked.n > 0,
          )
          if (!usable.length) {
            assert.equal(r.difference, null)
            assert.equal(r.support, 0)
            assert(r.strata.every((g) => g.weight === null))
            empty++
          } else {
            near(
              usable.reduce((s, g) => s + g.weight, 0),
              1,
            )
            for (const k of ['linked', 'unlinked']) {
              const rate = usable.reduce(
                (s, g) => s + (g.weight * g[k].changed) / g[k].n,
                0,
              )
              near(rate, r[k].standardized)
              assert.equal(
                r[k].excluded +
                  r.strata
                    .filter((g) => g.weight)
                    .reduce((s, g) => s + g[k].n, 0),
                r[k].n,
              )
              if (bin !== -1) near(rate, r[k].rate)
            }
            near(r.difference, r.linked.standardized - r.unlinked.standardized)
          }
          total++
        }
near(
  compareCohorts(study, 50, 0.5, -1, false, false).difference,
  0.3097083803029871,
)
near(
  compareCohorts(study, 50, 0.5, -1, true, false).difference,
  0.05206543067593561,
)
const invalid = structuredClone(study)
invalid.linked[1].windows[4].compared = 999999
assert.throws(
  () => compareCohorts(invalid, 50, 0.5, -1, false, false),
  /disjoint/,
)
assert.throws(
  () => compareCohorts(study, 42, 0.5, -1, false, false),
  /settings/,
)
console.log({ total, empty })
