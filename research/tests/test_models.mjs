import fs from 'node:fs'
import assert from 'node:assert/strict'
import { reflectance } from '../../apps/web/src/app/dashboard/research/optics.ts'
import {
  build,
  match,
  det,
} from '../../apps/web/src/app/dashboard/research/stack.ts'
import {
  predict,
  unknownGroup,
  compositionOnly,
} from '../../apps/web/src/app/dashboard/research/crystal.ts'
const load = (name) =>
  JSON.parse(
    fs.readFileSync(
      new URL(
        '../../services/analysis/app/research/atlas/' + name + '.json',
        import.meta.url,
      ),
    ),
  )
const optics = load('optics')
let worst = 0
for (const d of optics.designs) {
  const values = reflectance(optics, d.films, d.nm, 0)
  worst = Math.max(worst, ...values.map((v, i) => Math.abs(v - d.check[i])))
  const corners = []
  for (const a of [0, 20, 40])
    for (const x of [-3, 0, 3])
      for (const y of [-3, 0, 3]) {
        const power = reflectance(
          optics,
          d.films,
          [d.nm[0] + x, d.nm[1] + y],
          a,
        )
        assert(power.every((r) => r >= 0 && r <= 1))
        corners.push(power.reduce((s, r) => s + r, 0) / power.length)
      }
  assert(Math.abs(Math.max(...corners) - d.worst) < 1e-7)
}
assert(worst < 1e-7)
console.log('Optical parity, peak absolute reflectance difference', worst)
const net = load('ensemble')
for (let i = 0; i < net.examples.length; i++) {
  const result = predict(net, ...net.examples[i])
  assert(result.every((v, j) => Math.abs(v.mean - net.expected[i][j]) < 1e-5))
}
for (const bad of ['Og', 'Xx2Si', 'Na0O', '+Na', '()', 'GaGaN', 'C.2', ''])
  assert.equal(predict(net, bad, 1), null)
assert.equal(predict(net, 'Si', 231), null)
const layers = load('layers')
const bottom = layers.find((r) => r.id === 'JVASP-664'),
  film = layers.find((r) => r.id === 'JVASP-658')
assert(match(bottom, film, 1, 0.0001).length === 0)
assert.throws(() => match(bottom, film, 25, 0.05))
let cells = 0
for (const layer of [bottom, film, ...layers.filter((_, i) => i % 33 === 0)]) {
  const same = match(layer, layer, 3, 0)
  assert(same.length > 0)
  for (const item of [...same, ...match(layer, film, 6, 0.1)]) {
    const t = same.includes(item) ? layer : film
    const { sites, poscar } = build(layer, t, item, 3.3, [0.33, 0.67])
    assert(det(item.top) > 0 && det(item.bottom) > 0)
    assert(sites.length === item.atoms)
    assert(sites.every(([, u, v]) => u >= 0 && u < 1 && v >= 0 && v < 1))
    assert.equal(poscar.trim().split('\n').length, 8 + item.atoms)
    cells++
  }
}
console.log('Ensemble parity and supercell geometry checks passed', cells)
const transfer = load('transfer')
for (const sample of transfer.examples) {
  const value = unknownGroup(net, sample.formula)
  assert(
    Math.abs(
      compositionOnly(net, load('blind'), sample.formula)[0].mean -
        sample.blind,
    ) < 1e-7,
  )
  assert.equal(value.scores.length, transfer.groups)
  for (const name of ['uniform', 'empirical'])
    assert(Math.abs(value[name] - sample[name]) < 1e-7)
}
assert.equal(unknownGroup(net, 'Bad'), null)
assert.equal(
  unknownGroup(net, 'SiC').empirical,
  unknownGroup(net, 'CSi').empirical,
)
console.log(
  'Checked both space-group priors against NumPy',
  transfer.examples.length,
)
