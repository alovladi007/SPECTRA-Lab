import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import {
  alternatives,
  comparePhases,
  fromIndex,
  population,
  spreadExamples,
} from '../../apps/web/src/app/dashboard/research/families.ts'

const load = (k) =>
  JSON.parse(
    readFileSync('services/analysis/app/research/atlas/' + k + '.json'),
  )
const catalog = load('families'),
  study = load('family_study')
assert.equal(catalog.database, study.database)
assert.equal(catalog.links, study.links)
assert.equal(catalog.keys.length, 4123)
const bounds = { gap_min: 0.5, gap_max: 3, max_hull: 0.05, direct_margin: 0.05 }
const all = catalog.keys.map((key) => alternatives(catalog, key))
assert.equal(all.flat().length, 24796)
assert.deepEqual(alternatives(catalog, 'none'), [])
for (const r of load('links')) {
  const group = all[catalog.keys.indexOf(r.composition)]
  const member = group.find((v) => v.id === r.id)
  assert(member)
  for (const f of ['sg', 'gap', 'direct', 'hull', 'shard', 'ordinal'])
    assert.equal(r[f], member[f])
}
const first = {
  id: 'one',
  composition: 'X1',
  gap: 0.5,
  direct: 0.55,
  hull: 0.05,
  formation: -1,
}
const second = { ...first, id: 'two', gap: null, hull: null, formation: -1.05 }
const third = { ...first, id: 'three', formation: null }
const a = fromIndex(
  { composition: 'X1', rows: [second, first, third] },
  'one',
  'X1',
)
const example = comparePhases(a, 50, bounds)
assert.equal(example.considered, 2)
assert.equal(example.observed, 1)
assert.equal(example.matches, 1)
assert.equal(example.assessed, 1)
assert.equal(example.spread, null)
assert.equal(comparePhases([third], 0, bounds).ref, null)
assert.equal(comparePhases([{ ...first, direct: 0.4 }], 0, bounds).matches, 0)
assert.equal(comparePhases([{ ...first, hull: -1e-9 }], 0, bounds).matches, 0)
assert.throws(() =>
  fromIndex({ composition: 'X1', rows: [first, first] }, 'one', 'X1'),
)
assert.throws(() =>
  fromIndex({ composition: 'X1', rows: [first] }, 'missing', 'X1'),
)
assert.throws(() =>
  fromIndex({ composition: 'X1', rows: [first] }, 'one', 'Y1'),
)
assert.throws(() => population(study, 'all', 5, 0.5))
assert.throws(() => population(study, 'linked', 0, 0.41))
assert.throws(() => comparePhases([], NaN, bounds))
const full = population(study, 'all', -1, 0.5)
assert.equal(full.records, 5777914)
assert.equal(full.compositions, 3258894)
const linked = population(study, 'linked', -1, 0.5)
assert.equal(linked.series.find((v) => v.window === 50).changed, 956)
for (const [j, window] of study.windows.entries()) {
  const expected = study.bins.map(() => ({
    records: 0,
    represented: 0,
    compared: 0,
    positive: 0,
    crosses: 0,
    spread: study.spreads.map(() => 0),
    withinGroup: study.spreads.map(() => 0),
  }))
  for (const [i, group] of all.entries()) {
    const bin = Math.min(5, catalog.keys[i].match(/[A-Z]/g).length) - 1
    const stats = expected[bin]
    const evaluation = comparePhases(group, window, bounds)
    const v = evaluation.records.filter((r) => r.inside)
    stats.records += v.length
    stats.represented += Number(v.length > 0)
    if (v.length < 2) continue
    stats.compared++
    stats.positive += Number(v.some((r) => r.gap >= 0.1))
    stats.crosses += Number(
      v.some((r) => r.gap >= 0.1) && v.some((r) => r.gap < 0.1),
    )
    let same = 0
    for (const [k, r] of v.entries())
      for (let l = 0; l < k; l++)
        if (r.sg === v[l].sg) same = Math.max(same, Math.abs(r.gap - v[l].gap))
    for (const [k, delta] of study.spreads.entries()) {
      stats.spread[k] += Number(evaluation.spread + 1e-12 >= delta)
      stats.withinGroup[k] += Number(same + 1e-12 >= delta)
    }
  }
  for (const [i, result] of expected.entries())
    assert.deepEqual(result, study.linked[i].windows[j])
}
console.log(
  'Replayed all 4,123 linked compositions and 24,796 alternatives across every window and gap threshold.',
)

for (const [scope, compared, positive, changed, sameGroup] of [
  ['all', 465022, 73923, 17911, 3035],
  ['linked', 2465, 2429, 956, 107],
]) {
  const row = population(study, scope, -1, 0.5).series.find(
    (r) => r.window === 50,
  )
  assert.deepEqual(
    [row.compared, row.positive, row.changed, row.sameGroup],
    [compared, positive, changed, sameGroup],
  )
  for (const cutoff of study.spreads)
    for (const bin of [-1, ...study.bins.keys()])
      for (const r of population(study, scope, bin, cutoff).series)
        assert(r.changed <= r.positive && r.positive <= r.compared)
}

for (const group of [null, 5, 6])
  assert.equal(
    comparePhases([{ ...first, sg: 5 }], 50, { ...bounds, space_group: group })
      .matches,
    group === 6 ? 0 : 1,
  )
for (const bin of [-1, ...study.bins.keys()]) {
  for (const threshold of study.spreads) {
    for (const counts of population(study, 'linked', bin, threshold).series) {
      const ranked = spreadExamples(catalog, counts.window, threshold, bin)
      assert.equal(ranked.length, counts.changed)
      assert.equal(new Set(ranked.map((r) => r.key)).size, counts.changed)
      assert(
        ranked.every(
          (r, i) => r.count >= 2 && (!i || ranked[i - 1].spread >= r.spread),
        ),
      )
      for (const r of ranked.slice(0, 2)) {
        const ref = comparePhases(
          alternatives(catalog, r.key),
          counts.window,
          bounds,
        )
        assert.equal(ref.observed, r.count)
        assert.equal(ref.spread, r.spread)
      }
    }
  }
}

// A missing gap can anchor the formation minimum. A missing energy
// cannot qualify a gap, even if it would be the largest in the group.
const incomplete = {
  keys: ['X1'],
  offsets: [0, 4],
  columns: { formation: [-2, -1.975, -1.95, null], gap: [null, 1, 2, 5] },
}
assert.deepEqual(spreadExamples(incomplete, 25, 0.5, -1), [])
assert.deepEqual(spreadExamples(incomplete, 50, 0.5, -1), [
  { key: 'X1', count: 2, low: 1, high: 2, spread: 1 },
])
