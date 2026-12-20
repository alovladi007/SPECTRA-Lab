import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { createHash } from 'node:crypto'
import {
  join,
  select,
  summary,
  packet,
  grades,
  windows,
  separations,
  inputs,
  primary,
} from '../../apps/web/src/app/dashboard/research/gapOrderModel.ts'

const source = {}
for (const [key, hash] of Object.entries(inputs)) {
  const raw = readFileSync(
    'services/analysis/app/research/atlas/' + key + '.json',
  )
  assert.equal(createHash('sha256').update(raw).digest('hex'), hash)
  source[key] = JSON.parse(raw)
}
const families = join(source)
const pairs = select(families, primary)
const result = summary(pairs)
assert.equal(result.n, 251)
assert.equal(result.opt.same, 243)
assert.equal(result.opt.reversed, 7)
assert.equal(result.opt.tied, 1)
assert.equal(result.mbj.same, 233)
assert.equal(result.uncertainty.tail, 0.0002)
assert.equal(summary([]).opt.score, null)
assert.equal(summary(pairs.slice(0, 9)).uncertainty, null)
assert.throws(() => packet(primary, pairs, 'bogus'))
assert.throws(() => select(families, { ...primary, grade: 'inherited' }))
assert.throws(() => select(families, { ...primary, window: 25 }))
assert.throws(() => select(families, { ...primary, separation: NaN }))
const model = structuredClone(families)
for (const family of model) {
  family.rows.reverse()
  for (const row of family.rows) {
    row.mbj = 1
    row.opt = 100 - row.opt
  }
}
assert.deepEqual(
  select(model, primary).map((r) => [r.low.id, r.high.id]),
  pairs.map((r) => [r.low.id, r.high.id]),
)
assert.equal(summary(select(model, primary)).mbj.score, 0.5)
const synthetic = {
  key: 'C1',
  system: 'C',
  minimum: -1,
  rows: [
    { gap: 0.2, sg: 2, geometry: 'close', formation: -0.95 },
    { gap: 0.2, sg: 1, geometry: 'close', formation: -0.95 },
    { gap: 0.3, sg: 4, geometry: 'close', formation: -0.95 },
    { gap: 0.3, sg: 3, geometry: 'close', formation: -0.95 },
    { gap: 3, sg: 5, geometry: 'loose', formation: -1 },
  ],
}
const limited = { ...primary, window: 50 }
const [tie] = select([synthetic], limited)
assert.deepEqual([tie.low.sg, tie.high.sg], [1, 3])
assert.equal(select([{ ...synthetic, minimum: -1.01 }], limited).length, 0)
assert.equal(select([{ ...synthetic, minimum: null }], limited).length, 0)
const invalid = { ...source, links: [...source.links] }
invalid.links[0] = { ...invalid.links[0], gap: NaN }
assert.throws(() => join(invalid))
invalid.links[0] = invalid.links[1]
assert.throws(() => join(invalid))
let count = 0
for (const grade of Object.keys(grades)) {
  for (const window of windows) {
    let previous = Infinity
    for (const separation of separations) {
      const settings = { grade, window, separation }
      const rows = select(families, settings)
      assert.ok(rows.length <= previous)
      previous = rows.length
      assert.equal(rows.length, new Set(rows.map((p) => p.key)).size)
      const data = packet(settings, rows, rows.at(-1)?.key ?? null)
      if (process.argv.includes('--emit')) console.log(JSON.stringify(data))
      count++
    }
  }
}
assert.equal(count, 36)
if (!process.argv.includes('--emit')) console.log({ count, result })
