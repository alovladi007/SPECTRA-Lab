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
