import fs from 'node:fs'
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import {
  parseGroups,
  symmetryRanker,
} from '../../apps/web/src/app/dashboard/research/crystal.ts'
const load = (name) =>
  fs.readFileSync(
    new URL(
      '../../services/analysis/app/research/atlas/' + name + '.json',
      import.meta.url,
    ),
  )
const model = JSON.parse(load('symmetry')),
  raw = load('ensemble')
assert.equal(
  createHash('sha256').update(raw).digest('hex'),
  model.identity.network,
)
const rank = symmetryRanker(JSON.parse(raw), model)
for (const value of [
  '1',
  '0,1',
  '1,1',
  '14,014',
  '27,231',
  '1.1,2',
  '1,2,',
  '2,3e1',
])
  assert.equal(parseGroups(value), null)
assert.deepEqual(parseGroups('1, 17 45'), [1, 17, 45])
assert.equal(rank('Unknown', [1, 2]), null)
assert.equal(rank('Si', [227, 227]), null)
assert.deepEqual(rank('Si', [227, 186]), rank('Si2', [186, 227]))
let alternatives = 0,
  wins = 0,
  losses = 0,
  disagree = 0,
  sum = 0
for (const [formula, values] of model.cases) {
  const scores = rank(
    formula,
    values.map((x) => x[0]),
  )
  assert(scores, formula)
  assert.equal(scores.length, values.length)
  const rates = new Map(values.map(([sg, h, n]) => [sg, h / n]))
  for (const [sg, h, n, p, logit, votes] of values) {
    const row = scores.find((r) => r.sg === sg)
    assert(Math.abs(p - row.baseline) < 1e-8)
    assert(Math.abs(logit - row.score) < 1e-8)
    assert.equal(row.votes, votes, formula + ' ' + sg)
    alternatives++
  }
  const first = scores[0].sg,
    control = scores.sort((a, b) => b.baseline - a.baseline || a.sg - b.sg)[0]
      .sg
  disagree += Number(first !== control)
  const delta = rates.get(first) - rates.get(control)
  sum += delta
  wins += Number(delta > 0)
  losses += Number(delta < 0)
}
assert.equal(wins, model.test.wins)
assert.equal(losses, model.test.losses)
assert.equal(disagree, model.test.disagree)
assert.equal(alternatives, model.test.alternatives)
assert(Math.abs(sum / model.cases.length - model.test.delta) < 1e-10)
console.log({
  formulas: model.cases.length,
  alternatives,
  wins,
  losses,
  disagree,
})
