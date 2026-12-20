import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { gunzipSync } from 'node:zlib'
import {
  split,
  screenSensitivity,
  screenCollection,
} from '../../apps/web/src/app/dashboard/research/crystalSelection.ts'
const read = (name) =>
  readFileSync(
    new URL(
      '../../services/analysis/app/research/atlas/' + name,
      import.meta.url,
    ),
  )
const links = JSON.parse(read('links.json'))
const geometry = JSON.parse(read('geometry.json'))
const records = JSON.parse(gunzipSync(read('portable.json.gz'))).map(split)
const pairs = { kind: 'pairs', links, geometry, grade: 'close' }
const portable = { kind: 'portable', records }
const defaults = {
  gap_min: 0.5,
  gap_max: 3,
  direct_margin: 0.05,
  max_hull: 0.05,
  space_group: null,
  element: null,
}
const original = JSON.stringify(links)
let screens = 0
function check(source, bounds = {}, query = '') {
  const f = { ...defaults, ...bounds }
  if (source.kind === 'portable') f.max_hull = 0
  const { rows, audit } = screenCollection(source, f, query)
  const collection = source.records ?? source.links
  assert.equal(audit.total, collection.length)
  let count = audit.total
  for (const stage of audit.stages) {
    assert(stage.excluded >= 0)
    count -= stage.excluded
    assert.equal(stage.remaining, count)
  }
  assert.equal(count, rows.length)
  assert.equal(audit.matches, count)
  assert.equal(audit.compositions, new Set(rows.map((r) => r.composition)).size)
  // Independent eligibility check using element tokens in the source system.
  const expected = []
  for (const row of collection) {
    const system =
      row.system?.split('-') ?? row.composition.split(/[0-9]+/).filter(Boolean)
    if (f.element && !system.includes(f.element)) continue
    if (f.space_group && f.space_group !== row.sg) continue
    if (
      ![row.id, row.formula, row.jid ?? ''].some((x) =>
        x.toUpperCase().includes(query.trim().toUpperCase()),
      )
    )
      continue
    if (
      row.direct < row.gap ||
      row.direct - row.gap > f.direct_margin + 1e-10 ||
      row.hull > f.max_hull
    )
      continue
    const gaps = [row.gap]
    if (row.jid) {
      if (source.grade !== 'all' && geometry[row.id].geometry !== source.grade)
        continue
      if (row.reconstructed > f.max_hull) continue
      gaps.push(row.mbj, row.opt)
    }
    if (gaps.some((v) => v < f.gap_min || v > f.gap_max)) continue
    expected.push([row.id, Math.max(...gaps) - Math.min(...gaps)])
  }
  expected.sort((a, b) => a[1] - b[1])
  assert.deepEqual(
    rows.map((r) => r.id),
    expected.map((r) => r[0]),
  )
  screens++
  return { audit, rows }
}
assert.equal(check(pairs).rows.length, 537)
assert.equal(check(portable).rows.length, 22435)
assert.equal(check(portable, {}, 'no-such-record').audit.matches, 0)
for (const grade of ['all', 'close', 'loose', 'unresolved']) {
  const source = { ...pairs, grade }
  for (const element of [null, 'C', 'Cl', 'Si', 'Na', 'Ga']) {
    check(source, { element })
    check(source, { element, max_hull: 0, direct_margin: 0 })
  }
}
for (const element of [null, 'C', 'Cl', 'Si', 'Na', 'Ga']) {
  check(portable, { element })
  check(portable, {
    element,
    space_group: 225,
    gap_min: 0,
    gap_max: 10,
    direct_margin: 1,
  })
}
const all = { ...pairs, grade: 'all' }
const wide = { gap_min: 0, gap_max: 10, direct_margin: 1, max_hull: 0.3 }
assert.equal(check(all, wide, '  jVaSp-1996 ').rows[0].formula, 'NaI')
check(portable, wide, 'GaN')
check(portable, wide, 'agm003191273')
assert.equal(JSON.stringify(links), original)
const example = {
  ...links[0],
  gap: 1,
  direct: 1.05,
  opt: 2,
  mbj: 3,
  hull: 0.05,
  reconstructed: 0.05,
}
const tiny = {
  ...all,
  links: [
    example,
    { ...example, direct: 1.0501 },
    { ...example, reconstructed: 0.051 },
    { ...example, opt: 3.001 },
  ],
}
const audit = check(tiny).audit
assert.equal(audit.matches, 1)
assert.deepEqual(
  audit.stages.slice(-3).map((s) => s.excluded),
  [1, 1, 1],
)
console.log(
  screens,
  'screens verified on',
  links.length,
  'pairs and',
  records.length,
  'on-hull records, plus boundary cases',
)

for (const [source, f, n, both, either] of [
  [pairs, defaults, 8, [494, 484], [580, 568]],
  [portable, { ...defaults, max_hull: 0 }, 6, [21059, 21051], [23848, 23837]],
]) {
  const result = screenSensitivity(source, f, '')
  const baseline = check(source, f).rows.map((r) => r.id)
  assert.equal(result.changes.length, n)
  const runs = [new Set(baseline)]
  for (const c of result.changes) {
    const expected = check(source, { ...f, [c.field]: c.value })
    const ids = new Set(expected.rows.map((r) => r.id))
    runs.push(ids)
    assert.equal(ids.size, c.calculations)
    assert.equal(expected.audit.compositions, c.compositions)
    assert.equal(c.gained, [...ids].filter((id) => !runs[0].has(id)).length)
    assert.equal(c.lost, baseline.filter((id) => !ids.has(id)).length)
  }
  assert.deepEqual(
    result.commonIds,
    baseline.filter((id) => runs.every((r) => r.has(id))).sort(),
  )
  assert.deepEqual(result.always, {
    calculations: both[0],
    compositions: both[1],
  })
  assert.deepEqual(result.any, {
    calculations: either[0],
    compositions: either[1],
  })
}
const collapsed = {
  ...defaults,
  gap_min: 1,
  gap_max: 1,
  direct_margin: 0,
  max_hull: 0,
}
assert.deepEqual(
  screenSensitivity(portable, collapsed, 'missing-record').changes.map(
    (c) => c.value,
  ),
  [0.95, 1.05, 0.005],
)
assert.throws(
  () => screenSensitivity(pairs, { ...defaults, gap_max: 1.03 }, ''),
  RangeError,
)
assert.equal(
  screenSensitivity(all, defaults, '  JVASP-1996 ').any.calculations,
  0,
)
console.log(
  'Verified one-step changes, core IDs, union, ties, fixed search and slider limits',
)
