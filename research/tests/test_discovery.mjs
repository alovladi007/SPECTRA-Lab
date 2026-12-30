import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { readFileSync, writeFileSync } from 'node:fs'
import {
  benchmark,
  defaults,
  displayFormula,
  parseFormula,
  predictFormula,
  search,
  searchPacket,
  substitutions,
  verifyDiscovery,
} from '../../apps/web/src/app/dashboard/research/discoveryModel.ts'

const atlas = JSON.parse(
  readFileSync(
    new URL(
      '../../services/analysis/app/research/atlas/discovery.json',
      import.meta.url,
    ),
  ),
)
const close = (x, y) =>
  assert(Math.abs(x - y) < 1e-10, x + ' differs from ' + y)
// Verify the same parsed release even if a loader changes key order.
const source = Object.fromEntries(
  Object.entries(structuredClone(atlas)).reverse(),
)
source.general.network.parameters = Object.fromEntries(
  Object.entries(source.general.network.parameters).reverse(),
)
const pending = verifyDiscovery(source)
source.general.center += 0.25
const { data: checked, roster } = await pending
assert.deepEqual(checked, atlas)
assert.notEqual(checked, source)
assert.equal(roster.length, 2530)
const systems = new Map()
for (const row of roster) {
  const system = row.species.map((s) => s.element).join('-')
  assert.equal(
    createHash('sha256').update(system).digest().readUInt32BE(0) % 10,
    0,
  )
  const error = Math.abs(row.graph - row.formation)
  systems.set(system, Math.max(error, systems.get(system) ?? 0))
  assert.equal(parseFormula(atlas, displayFormula(row.key)).key, row.key)
}
assert.equal(systems.size, 1869)
for (const c of atlas.calibration) {
  assert.equal(
    [...systems.values()].filter((v) => v <= c.radius).length,
    c.systems,
  )
  assert.equal(
    roster.filter((r) => Math.abs(r.graph - r.formation) <= c.radius).length,
    c.rows,
  )
}
for (const method of ['median', 'ridge', 'graph']) {
  const errors = roster.map(
    (r) => (method === 'median' ? atlas.median : r[method]) - r.formation,
  )
  const mean = (f) => errors.reduce((a, v) => a + f(v), 0) / errors.length
  close(mean(Math.abs), atlas.metrics[method].mae)
  close(Math.sqrt(mean((v) => v * v)), atlas.metrics[method].rmse)
  close(
    mean((v) => v),
    atlas.metrics[method].bias,
  )
}

assert.deepEqual(predictFormula(atlas, 'O6Ga4'), predictFormula(atlas, 'Ga2O3'))
assert.deepEqual(
  predictFormula(atlas, 'OGa2O2'),
  predictFormula(atlas, 'Ga2O3'),
)
assert.equal(displayFormula('C11H21N1O10'), 'C11H21NO10')
for (const formula of [
  '',
  '00',
  'Na0Cl',
  'Yb-2',
  'Xx',
  'He',
  'Ga2 O3',
  'Al(OH)3',
  'Fe0.5S',
  'O012',
  'Li96F',
  'AlBCClCaDyFO',
]) {
  assert.throws(() => predictFormula(atlas, formula), undefined, formula)
}
const yb = atlas.elements.indexOf('Yb')
assert.ok(yb >= 0)
assert.ok(roster.every((row) => row.species.every((s) => s.index !== yb)))
for (const change of [
  (copy) => {
    copy.networks[0].parameters.bias[0] += 0.005
  },
  (copy) => {
    copy.networks[0].parameters.embedding[yb][0] += 0.5
  },
  (copy) => {
    copy.general.network.parameters.embedding[yb][0] += 1e-9
  },
  (copy) => {
    copy.center += 1e-9
  },
  (copy) => {
    copy.general.center += 0.25
  },
  (copy) => {
    copy.general.support[yb][1] += 1e-9
  },
  (copy) => {
    copy.ridge.weights[yb] += 1e-9
  },
  (copy) => {
    copy.test[0][2] += 1e-9
  },
  (copy) => {
    copy.elements.reverse()
  },
  (copy) => {
    delete copy.general
  },
]) {
  const altered = structuredClone(atlas)
  change(altered)
  await assert.rejects(verifyDiscovery(altered), /release fingerprint mismatch/)
}
for (const opts of [
  { level: 99 },
  { budget: 0 },
  { budget: 101 },
  { targetMeV: NaN },
  { targetMeV: 10 },
  { toleranceMeV: 0 },
  { arity: 8 },
  { contains: 'He' },
  { contains: 'Si', excludes: 'Si' },
]) {
  assert.throws(() => search(atlas, roster, { ...defaults, ...opts }))
}
const normal = search(atlas, roster, defaults)
assert.deepEqual(
  [normal.hits, normal.ridgeHits, normal.available],
  [19, 5, 108],
)
// Scramble all labels. Both shortlists must still be identical.
const scrambled = search(
  atlas,
  roster.map((r) => ({ ...r, formation: r.formation + 10 })),
  defaults,
)
for (const field of ['graph', 'ridge'])
  assert.deepEqual(
    normal[field].map((r) => r.key),
    scrambled[field].map((r) => r.key),
  )
assert.equal(scrambled.hits, 0)
assert.throws(() => searchPacket(atlas, roster, defaults, 'unsupported'))

const packets = []
for (const opts of [
  {},
  {
    contains: 'O',
    excludes: 'Li',
    arity: 3,
    targetMeV: -2200,
    level: 95,
    budget: 100,
  },
  { contains: 'Yb', level: 80, budget: 1, targetMeV: 0, toleranceMeV: 1 },
  { arity: 1, budget: 100, toleranceMeV: 500, targetMeV: -4500 },
]) {
  const settings = { ...defaults, ...opts }
  const r = search(atlas, roster, settings)
  const packet = searchPacket(
    atlas,
    roster,
    settings,
    r.graph.at(-1)?.key ?? '',
  )
  assert.equal(
    packet.candidates.length,
    Math.min(settings.budget, r.eligible.length),
  )
  assert.equal(packet.candidates.length, packet.ridgeOrder.length)
  for (const row of r.graph) {
    const elements = row.species.map((s) => s.element)
    assert(!settings.arity || elements.length === settings.arity)
    assert(!settings.contains || elements.includes(settings.contains))
    assert(!elements.includes(settings.excludes))
  }
  packets.push(packet)
}
assert.equal(packets[2].eligible, 0)
for (const [formula, element] of [
  ['Ga2O3', 'Ga'],
  ['Se', 'Se'],
  ['Ca1Cu1Lu1Se3', 'Se'],
]) {
  const packet = substitutions(atlas, formula, element, -1500)
  assert.equal(
    new Set(packet.alternatives.map((r) => r.key)).size,
    atlas.elements.length - packet.initial.species.length,
  )
  for (const r of packet.alternatives) {
    const species = parseFormula(atlas, r.key).species
    assert(!species.some((s) => s.element === element))
    assert(species.some((s) => s.element === r.element))
  }
  packets.push(packet)
}
assert.throws(() => substitutions(atlas, 'Ga2O3', 'C', -1500))
assert.throws(() => substitutions(atlas, 'Ga2O3', 'Ga', -1500, 'invalid'))
if (atlas.general) {
  const control = substitutions(atlas, 'Ga2O3', 'Ga', -1500, 'general')
  assert.equal(control.generalModelSHA256, atlas.general.modelSHA256)
  assert.equal(control.alternatives.length, 82)
  assert.notEqual(control.initial.general, control.initial.graph)
  assert(!control.initial.generalOutside.length)
  assert.notDeepEqual(
    control.alternatives.map((r) => r.key),
    packets[4].alternatives.map((r) => r.key),
  )
  for (let i = 1; i < control.alternatives.length; i++) {
    const diff = (r) => Math.abs(r.general + 1.5)
    assert(
      diff(control.alternatives[i]) >= diff(control.alternatives[i - 1]) - 1e-9,
    )
  }
  packets.push(control)
}
const grid = benchmark(atlas, roster)
assert.deepEqual(
  [grid.decisions, grid.graphHits, grid.ridgeHits],
  [340, 266, 59],
)
close(grid.expectedHits, 8.134387351778656)
packets.push(grid)
if (process.argv[2]) writeFileSync(process.argv[2], JSON.stringify(packets))
console.log(
  'Discovery replayed',
  roster.length,
  'formulas and',
  packets.length,
  'exports',
)
