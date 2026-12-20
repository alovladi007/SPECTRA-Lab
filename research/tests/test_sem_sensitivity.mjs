import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { cropSensitivity } from '../../apps/web/src/app/dashboard/research/semSensitivity.ts'

const { rows } = JSON.parse(
  readFileSync(
    new URL(
      '../../services/analysis/app/research/atlas/sem_audit.json',
      import.meta.url,
    ),
  ),
)
const original = structuredClone(rows)
const frames = cropSensitivity(rows)
assert.deepEqual(
  frames.map((x) => x.dose),
  [50, 60, 70, 80],
)
assert.deepEqual(
  frames.map((x) => x.counts.map((t) => t.positive)),
  [
    [0, 0, 12, 12, 10],
    [12, 12, 12, 12, 11],
    [12, 12, 12, 12, 5],
    [12, 12, 12, 12, 12],
  ],
)
assert.deepEqual(
  frames.map((x) => x.positiveAll),
  [0, 11, 5, 12],
)
assert.deepEqual(
  frames.map((x) => x.counts[4].lost),
  [0, 1, 7, 0],
)
assert.deepEqual(
  frames.map((x) => x.counts[2].gained),
  [12, 0, 0, 0],
)
for (const f of frames)
  for (const c of f.counts) {
    const cuts = rows.filter((x) => x.dose === f.dose)
    const pairs = cuts
      .map((r) => r.trims.find((t) => t.trim === c.trim).withheld - r.withheld)
      .sort((a, b) => b - a)
    assert.equal(c.n, 12)
    assert.equal(c.medianChange, (pairs[5] + pairs[6]) / 2)
    assert.equal(c.positive - f.counts[0].positive, c.gained - c.lost)
  }
assert.deepEqual(rows, original)
assert.deepEqual(
  cropSensitivity(
    [...rows].reverse().map((r) => ({ ...r, trims: [...r.trims].reverse() })),
  ),
  frames,
)
const example = (cut, base, target) => ({
  dose: 50,
  cut,
  block: 4,
  withheld: base,
  trims: [
    { trim: 0, withheld: base },
    target === null ? null : { trim: 16, withheld: target },
  ],
})
const incomplete = cropSensitivity([
  example(0.35, 0, 1),
  example(0.5, 1, 0),
  example(0.65, 0, null),
])[0]
assert.equal(incomplete.complete, 0)
assert.deepEqual(incomplete.counts[1], {
  trim: 16,
  n: 2,
  positive: 1,
  gained: 1,
  lost: 1,
  medianChange: 0,
})
assert.equal(incomplete.counts[2].medianChange, null)
assert.equal(
  cropSensitivity([example(0.35, 0, 1)])[0].counts[1].medianChange,
  1,
)
assert.throws(() => cropSensitivity([rows[0], rows[0]]))
assert.throws(() => cropSensitivity([{ ...rows[0], trims: [] }]))
assert.throws(() =>
  cropSensitivity([
    { ...rows[0], trims: [...rows[0].trims, rows[0].trims[0]] },
  ]),
)
console.log(
  'Verified 240 archived crop settings, matched differences, incomplete comparisons and ties',
)
