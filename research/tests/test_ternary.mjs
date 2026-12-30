// Node's native type stripper requires the extension on this browser import.
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { registerHooks } from 'node:module'

const hook = registerHooks({
  resolve(specifier, context, next) {
    return next(
      specifier === './materialModel' ? './materialModel.ts' : specifier,
      context,
    )
  },
})
const {
  decompose,
  energyTolerance,
  fractionTolerance,
  minima,
  normalize,
  stoichiometry,
  surface,
} = await import('../../apps/web/src/app/dashboard/research/ternaryModel.ts')
hook.deregister()

const atlas = JSON.parse(
  readFileSync('services/analysis/app/research/atlas/ternary.json'),
)
assert.equal(atlas.schema, 'spectra.ternary.v1')
assert.equal(atlas.source.license, 'CC BY 4.0')
assert.equal(fractionTolerance, 1e-10)
assert.equal(energyTolerance, 1e-9)
const close = (x, y, tolerance = fractionTolerance) =>
  assert.ok(Math.abs(x - y) <= tolerance, x + ' vs ' + y)
for (const invalid of [
  [0, 0, 0],
  [0, -1, 1],
  [1, NaN, 1],
  [0, 1, Infinity],
  [1, 1],
]) {
  assert.throws(() => normalize(invalid))
}
assert.throws(() => stoichiometry(['Cu', 'In', 'Se'], 'CuGaSe2'))
const results = []
let count = 0
for (const [name, data] of Object.entries(atlas.systems)) {
  const h = surface(name, data)
  const rows = minima(h)
  function check(target) {
    count++
    const m = decompose(h, target)
    const total = target.reduce((x, y) => x + y)
    assert.ok(m.phases.length >= 1 && m.phases.length <= 3)
    close(
      m.phases.reduce((s, p) => s + p.weight, 0),
      1,
    )
    for (const phase of m.phases) {
      assert.ok(phase.weight > 0 && phase.weight <= 1)
      assert.ok(rows.some((r) => r.id === phase.id && r.vertex))
    }
    for (let i = 0; i < 3; i++) {
      const x = m.phases.reduce(
        (s, p) => s + (p.weight * p.atoms[i]) / p.atoms.reduce((x, y) => x + y),
        0,
      )
      close(x, target[i] / total)
      close(x, m.reconstructed[i])
    }
    close(
      m.phases.reduce((s, p) => s + p.weight * p.formation, 0),
      m.energy,
      energyTolerance,
    )
    close(m.energy, m.bound, energyTolerance)
    assert.ok(
      m.massError <= fractionTolerance && m.boundError <= energyTolerance,
    )
    return m
  }
  for (const p of rows) {
    const m = check(p.atoms)
    assert.ok(p.above >= 0)
    close(p.formation - p.above, m.energy, energyTolerance)
    if (p.vertex)
      assert.deepEqual(
        m.phases.map((q) => q.id),
        [p.id],
      )
  }
  for (const { indices } of h.faces) {
    // Every face centroid and each of its three open edges.
    for (const keep of [
      indices,
      ...indices.map((i) => indices.filter((j) => i !== j)),
    ]) {
      const m = check(
        [0, 1, 2].map((i) => keep.reduce((s, j) => s + rows[j].x[i], 0)),
      )
      assert.deepEqual(
        m.phases.map((p) => p.id).sort(),
        keep.map((i) => rows[i].id).sort(),
      )
      for (const p of m.phases) close(p.weight, 1 / keep.length)
    }
  }
  for (const target of [
    [25, 30, 45],
    [5, 7, 11],
    [1, 0, 2],
    [1e-12, 0.5, 0.5],
    stoichiometry(h.elements, data.example),
  ]) {
    const m = check(target)
    results.push({ name, target, energy: m.energy })
    close(check(target.map((x) => x * 0.25)).energy, m.energy, energyTolerance)
  }
  assert.throws(() => surface(name, { ...data, facets: data.facets.slice(1) }))
  assert.throws(() => surface(name, { ...data, facets: [[0, 0, 0]] }))
}
const copper = surface('Cu-In-Se', atlas.systems['Cu-In-Se'])
const mix = decompose(copper, [25, 30, 45])
assert.deepEqual(
  mix.phases.map((p) => p.key),
  ['Cu1', 'In1Se1', 'Cu1In1Se2'],
)
mix.phases.forEach((p, i) => close(p.weight, [0.1, 0.3, 0.6][i]))
close(decompose(copper, [1, 1, 2]).energy, -0.41421232, energyTolerance)
if (process.argv.includes('--emit')) console.log(JSON.stringify(results))
else
  console.log(
    count,
    'balanced decompositions across',
    Object.keys(atlas.systems).length,
    'systems',
  )
