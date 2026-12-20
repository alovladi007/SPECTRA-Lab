import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import {
  auditSeeds,
  reserveSites,
} from '../../apps/web/src/app/dashboard/research/waferAudit.ts'
import {
  plans,
  scenarios,
  trial,
} from '../../apps/web/src/app/dashboard/research/waferStudy.ts'
import { budgets, pair } from '../wafer_confirmation.mjs'
import {
  choose,
  score,
  splits,
  run,
  first,
  firstSeed,
} from '../wafer_split_study.mjs'

const close = (a, b) => assert(Math.abs(a - b) < 2e-9, a + ' vs ' + b)
assert.deepEqual(splits, auditSeeds)
assert.equal(firstSeed, 930000)
const { rows } = trial(firstSeed, 0)
const held = splits.map((s) => reserveSites(rows, s).audit.map((r) => r.index))
assert.equal(new Set(held.flat()).size, 138)
const overlap = held.flatMap((s, i) =>
  held.slice(0, i).map((t) => t.filter((k) => s.includes(k)).length),
)
assert.deepEqual([Math.min(...overlap), Math.max(...overlap)], [6, 11])

// The majority of split winners can differ from the lowest average.
const reference = [
  [1, 2, 5],
  [1, 2, 5],
  [1, 2, 5],
  [10, 1, 5],
  [10, 1, 5],
]
assert.deepEqual(choose(reference), { individual: [0, 0, 0, 1, 1], common: 1 })
const example = reference.map((r) =>
  r.map((v, i) => ({ reference: v, refit: [2, 3, 1][i], truth: [4, 1, 7][i] })),
)
const one = score(example)
assert.equal(one.strategy, 'coverage')
assert.equal(one.repeat, 0)
close(one.vsSingle, 0.6)
close(one.vsInformation, 1)
close(one.truthVsSingle, -1.8)
close(one.agreement, 0.4)
assert.equal(one.allAgree, 0)
assert.equal(
  score(example.map((r) => r.map((v) => ({ ...v, refit: 100 - v.refit }))))
    .strategy,
  one.strategy,
)
assert.equal(
  score(example.map((r) => r.map((v) => ({ ...v, reference: 2 })))).strategy,
  'information',
)

const small = run(1, 2)
const independently = [first, first + 1].map((i) =>
  splits.map((s) => pair(i, 1, s)),
)
for (const [k, row] of small.entries()) {
  const points = independently.map((rs) => {
    const totals = plans.map((_, j) =>
      rs.reduce((s, r) => s + r[k][j].reference, 0),
    )
    const j = totals.indexOf(Math.min(...totals))
    return (
      rs.reduce((s, r) => s + (r[k][j].refit - r[k].at(-1).refit), 0) /
      splits.length
    )
  })
  close(row.vsSingle, (points[0] + points[1]) / 2)
  close(row.vsSingle_se, Math.abs(points[1] - points[0]) / 2)
}
console.log(
  'Verified reference-only selection, split overlap and paired standard errors',
)
const [header, ...lines] = readFileSync(
  new URL('../wafer_split_study.csv', import.meta.url),
  'utf8',
)
  .trim()
  .split(/\r?\n/)
const fields = header.split(',')
assert.equal(lines.length, scenarios.length * budgets.length)
for (const scenario of scenarios)
  for (const budget of budgets) {
    const cells = lines.shift().split(',')
    assert.equal(cells.length, fields.length)
    assert(cells.every(Boolean))
    const row = Object.fromEntries(
      fields.map((k, i) => [k, i ? Number(cells[i]) : cells[i]]),
    )
    assert.deepEqual(
      [row.scenario, row.budget, row.pairs],
      [scenario, budget, 1024],
    )
    assert.equal(
      plans.reduce((s, p) => s + row['wins_' + p], 0),
      1024,
    )
    close(row.vsSingle, row.refit - row.single)
    close(row.vsInformation, row.refit - row.information)
    for (const name of ['repeat', 'allAgree']) {
      assert(row[name] >= 0 && row[name] <= 1)
      close(row[name], Math.round(row[name] * 1024) / 1024)
      close(row[name + '_se'], Math.sqrt((row[name] * (1 - row[name])) / 1023))
    }
    assert(row.agreement >= row.allAgree && row.agreement <= 1)
    for (const name of fields.filter((k) => k.endsWith('_se'))) {
      assert(Number.isFinite(row[name]) && row[name] >= 0)
      assert(Number.isFinite(row[name.slice(0, -3)]))
    }
  }
console.log('Verified all 12 archived split comparisons')
