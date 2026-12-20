import { readFileSync } from 'node:fs'
import { createHash } from 'node:crypto'
import assert from 'node:assert/strict'
import {
  join,
  packet,
  windows,
  scales,
  radii,
  primary,
  shares,
  study,
} from '../../apps/web/src/app/dashboard/research/phaseBoundModel.ts'

const raw = (name) =>
  readFileSync('services/analysis/app/research/atlas/phase_' + name + '.json')
const model = JSON.parse(raw('triage')),
  alt = JSON.parse(raw('alternatives')),
  credit = JSON.parse(raw('risk')).credit
const groups = join(model, alt)
const key = model.ranking[0].key
const first = packet(model, credit, groups, primary, key)
assert.equal(
  createHash('sha256').update(raw('alternatives')).digest('hex'),
  first.archive,
)
assert.deepEqual(first.result.conflicts, [621, 706, 761])
assert.deepEqual(first.result.atQuarter, [260, 412, 534])
assert.throws(() => study(groups, { ...primary, window: 50 }))
assert.throws(() => study(groups, { ...primary, scale: true }))
assert.throws(() => packet(model, credit, groups, primary, 'missing'))
const invalid = structuredClone(alt)
invalid.rows[key][0][0] = 'wrong'
assert.throws(() => join(model, invalid))
assert.deepEqual(
  shares(
    [
      ['a', 0, 1],
      ['b', 0.025, 0],
    ],
    { ...primary, scale: 0 },
  ),
  [0, 0.5, 0.5],
)
let count = 0
for (const window of windows)
  for (const scale of scales) {
    let prior
    for (const radius of radii) {
      if (radius + window > 50) continue
      const data = packet(model, credit, groups, { window, scale, radius }, key)
      const result = data.result
      assert.equal(
        result.conflicts[1],
        { 5: 263, 10: 414, 25: 706, 50: 944 }[window],
      )
      result.rows.forEach(({ shares: [a, b, c] }, i) => {
        assert.ok(0 <= a && a <= b && b <= c && c < 1)
        if (prior)
          assert.ok(
            a <= prior.rows[i].shares[0] && c >= prior.rows[i].shares[2],
          )
      })
      prior = result
      if (process.argv.includes('--emit')) console.log(JSON.stringify(data))
      count++
    }
  }
assert.equal(count, 64)
if (!process.argv.includes('--emit'))
  console.log('Checked 64 scenarios on 1,957 compositions')
