// Compare every row of the independent SQLite scan with the Studio controls.
// This report has only numbers and blank fields, with no quoted CSV fields.
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { compareCohorts } from '../../apps/web/src/app/dashboard/research/families.ts'

const study = JSON.parse(
  readFileSync('services/analysis/app/research/atlas/family_study.json'),
)
const [header, ...lines] = readFileSync(
  'research/family_sensitivity.csv',
  'utf8',
)
  .trimEnd()
  .split(/\r?\n/)
const fields = header.split(',')
assert.equal(lines.length, study.windows.length * study.spreads.length * 4)
const seen = new Set()
let absent = 0
for (const line of lines) {
  const values = line.split(',')
  assert.equal(values.length, fields.length)
  const row = Object.fromEntries(
    fields.map((f, i) => [f, values[i] === '' ? null : Number(values[i])]),
  )
  const {
    window_mev_per_atom: window,
    spread_ev: spread,
    positive_only: positive,
    within_space_group: within,
  } = row
  assert([0, 1].includes(positive) && [0, 1].includes(within))
  assert.equal(row.minimum_per_cohort, 1)
  const key = [window, spread, positive, within].join('/')
  assert(!seen.has(key))
  seen.add(key)
  const baseline = compareCohorts(
    study,
    window,
    spread,
    -1,
    !!positive,
    !!within,
  )
  for (const side of ['linked', 'unlinked']) {
    assert.equal(row[side + '_total'], baseline[side].n)
    const n = row[side + '_retained']
    assert(
      Number.isInteger(n) && n >= row.shared_strata && n <= baseline[side].n,
    )
  }
  if (baseline.difference === null) assert.equal(row.element_only_pp, null)
  else {
    assert(Number.isFinite(row.element_only_pp))
    assert(Math.abs(100 * baseline.difference - row.element_only_pp) < 1e-8)
  }
  if (!row.shared_strata) {
    absent++
    assert.equal(row.retained_element_only_pp, null)
    assert.equal(row.matched_difference_pp, null)
    assert.equal(row.matched_linked_pct, null)
    assert.equal(row.matched_unlinked_pct, null)
    continue
  }
  for (const v of [row.matched_linked_pct, row.matched_unlinked_pct])
    assert(Number.isFinite(v) && v >= 0 && v <= 100)
  assert(Number.isFinite(row.matched_difference_pp))
  assert(
    Math.abs(
      row.matched_linked_pct -
        row.matched_unlinked_pct -
        row.matched_difference_pp,
    ) < 2e-8,
  )
  if (key === '50/0.5/1/0') {
    assert.equal(row.shared_strata, 60)
    assert.equal(row.linked_retained, 2411)
    assert.equal(row.unlinked_retained, 70899)
    assert.equal(row.retained_element_only_pp, 5.44334052)
    assert.equal(row.matched_difference_pp, 1.44887742)
  }
}
console.log(
  'Verified',
  seen.size,
  'Studio comparisons,',
  absent,
  'without exact support',
)
