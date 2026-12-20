import { index } from '../../apps/web/src/app/dashboard/research/searchTitles.ts'
import fs from 'node:fs'
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
const load = (name) =>
  fs.readFileSync(
    new URL(
      '../../services/analysis/app/research/atlas/' + name + '.json',
      import.meta.url,
    ),
  )
const model = JSON.parse(load('latent')),
  raw = load('publications'),
  data = JSON.parse(raw)
assert.equal(
  createHash('sha256').update(raw).digest('hex'),
  model.publication_sha256,
)
assert.equal(new Set(data.records.map((r) => r[0])).size, data.records.length)
const db = index(data, model)
for (const [a, b] of [
  ['EUV lithography', 'roughness'],
  ['silicon carbide', 'MOSFET'],
  ['wafer', 'defect'],
  ['thin films', 'ellipsometry'],
]) {
  const hits = db.search(a, b, '', 1990, true, 'fit')
  console.log(a, b, hits.length, hits[0]?.row[1])
  assert(hits.length > 0)
  assert(
    hits.every(({ row }) =>
      db.tokens(a + ' ' + b).every((w) => db.tokens(row[1]).includes(w)),
    ),
  )
  assert(hits.every((v, i) => i === 0 || hits[i - 1].score >= v.score))
}
assert.equal(db.search('notfound498375', '', '', 1990, true, 'fit').length, 0)
assert.equal(
  db.search('https://doi.org/' + data.records[0][0], '', '', 1990, true, 'fit')
    .length,
  1,
)

import {
  buildRouter,
  retention,
  reviewRule,
} from '../../apps/web/src/app/dashboard/research/titleRouter.ts'

const router = JSON.parse(load('title_router')),
  report = JSON.parse(load('topics'))
assert.equal(router.source_sha256, model.publication_sha256)
assert.deepEqual(router.fields, data.sections)
const predict = buildRouter(router)
assert.equal(predict('the and for of'), null)
assert.equal(predict('SiC MOSFET', true), null)
assert.deepEqual(predict('ＦｉｎＦＥＴ'), predict('finfet'))
assert.throws(() => buildRouter({ ...router, weights: '' }))
assert.equal(reviewRule(0.85, 2, 85), false)
assert.equal(reviewRule(0.95, 1, 85), true)
let correct = 0,
  top3 = 0,
  masked = 0,
  empty = 0
const truth = new Map(report.decisions.map(([i, t]) => [i, t]))
for (const [j, [index, t, p, score, k]] of router.decisions.entries()) {
  assert.equal(truth.get(index), t)
  assert(truth.delete(index))
  const title = data.records[index][1]
  const output = predict(title)
  assert(output)
  assert.equal(output.known.length, k)
  assert.equal(output.ranked[0].id, p)
  assert(Math.abs(output.ranked[0].score - score) < 1e-8)
  assert(Math.abs(output.ranked.reduce((s, r) => s + r.score, 0) - 1) < 1e-10)
  assert(
    Math.abs(
      output.contributions.reduce((s, r) => s + r.margin, output.intercept) -
        output.margin,
    ) < 1e-9,
  )
  correct += Number(t === p)
  top3 += Number(output.ranked.slice(0, 3).some((r) => r.id === t))
  const alt = predict(title, true)?.ranked[0].id ?? -1
  assert.equal(alt, router.stress.masked[j])
  masked += Number(t === alt)
  empty += Number(alt === -1)
}
assert.equal(truth.size, 0)
assert.equal(correct, router.test.correct)
assert.equal(top3, router.test.top3)
assert.equal(masked, router.stress.correct)
assert.equal(empty, router.stress.empty)
assert.equal(retention(router, 100).n, 0)
console.log({ correct, top3, masked, empty, retained: retention(router, 85) })
