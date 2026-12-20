import assert from 'node:assert/strict'
import { readFileSync, writeFileSync } from 'node:fs'
import {
  packet,
  inspect,
  summarize,
} from '../../apps/web/src/app/dashboard/research/phaseRiskModel.ts'

const data = JSON.parse(
  readFileSync(
    new URL(
      '../../services/analysis/app/research/atlas/phase_risk.json',
      import.meta.url,
    ),
  ),
)
assert.deepEqual(data.totals, { rows: 5777914, compositions: 3258894 })
assert.deepEqual(data.states, ['none', 'single', 'agree', 'mixed', 'unknown'])
const sum = (a) => a.reduce((x, y) => x + y, 0)
let tested = 0,
  checked = 0
for (const screen of data.screens.keys()) {
  for (let bin = -1; bin < data.bins.length; bin++) {
    const curve = summarize(data, screen, bin)
    for (const [i, cell] of curve.entries()) {
      tested++
      assert.equal(
        sum(cell.counts),
        bin === -1 ? data.totals.compositions : sum(curve[0].counts),
      )
      assert(cell.multiGroup <= cell.agree && cell.passes <= cell.rows)
      if (i) {
        const prev = curve[i - 1]
        assert.deepEqual(cell.transitions.map(sum), prev.counts)
        assert.deepEqual(
          cell.counts.map((_, j) => sum(cell.transitions.map((row) => row[j]))),
          cell.counts,
        )
        assert(cell.rows >= prev.rows && cell.passes >= prev.passes)
        assert.equal(
          cell.transitions[3][3] + cell.transitions[3][4],
          prev.mixed,
        )
        assert.equal(
          cell.newlyMixed + cell.transitions[0][3] + cell.transitions[3][3],
          cell.mixed,
        )
      } else assert.equal(cell.newlyMixed, null)
      for (const kind of ['agree', 'mixed']) {
        const keys = cell.examples[kind]
        assert.equal(new Set(keys).size, keys.length)
        assert.equal(keys.length > 0, cell[kind] > 0)
        if (!keys.length)
          assert.deepEqual(packet(data, screen, bin, i, kind, '').example, [])
        for (const key of keys) {
          const output = packet(data, screen, bin, i, kind, key)
          const rows = output.example.filter((r) => r.inside)
          assert(rows.length >= 2)
          assert(rows.some((r) => r.result === 'Pass'))
          assert(!rows.some((r) => r.result === 'Unknown'))
          assert.equal(
            rows.every((r) => r.result === 'Pass'),
            kind === 'agree',
          )
          checked++
        }
      }
    }
  }
}
assert.throws(() => summarize(data, 4, 0))
assert.throws(() => summarize(data, 0, 5))
assert.throws(() => packet(data, 0, -1, 4, 'agree', 'outside'))
const rule = data.screens[0]
const sample = inspect(
  [
    ['a', 1, -1, 1.2196, 1.2696, 0.05, 0, 0],
    ['b', 1, -0.95, 1.2196, 1.2697, 0, 0, 1],
    ['c', 1, -0.949, 1, null, 0, 0, 2],
  ],
  rule,
  50,
)
assert.deepEqual(
  sample.map((r) => [r.inside, r.result]),
  [
    [true, 'Pass'],
    [true, 'Directness'],
    [false, 'Unknown'],
  ],
)
const defaults = summarize(data, 0, -1)[4]
if (process.argv[2])
  writeFileSync(
    process.argv[2],
    JSON.stringify(packet(data, 0, -1, 4, 'mixed', defaults.examples.mixed[0])),
  )
console.log({
  tested,
  checked,
  counts: defaults.counts,
  passes: defaults.passes,
  changes: defaults.newlyMixed,
})
