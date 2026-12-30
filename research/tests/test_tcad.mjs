import assert from 'node:assert/strict'
import { writeFileSync } from 'node:fs'
import { join } from 'node:path'
import {
  bias,
  constants,
  defaults,
  inspect,
  material,
  meshes,
  packet,
  reference,
  steps,
  stepV,
  sweep,
} from '../../apps/web/src/app/dashboard/research/tcadModel.ts'

function close(a, b, tolerance) {
  assert(
    Math.abs(a - b) <= tolerance,
    a + ' differs from ' + b + ' beyond ' + tolerance,
  )
}
const normal = packet(defaults, 100)
const m = normal.sweep.material
const cox = m.cox_F_m2
const eps = constants.vacuum_F_m * constants.siliconRelative
const ns = normal.sweep.rows
assert.equal(ns.length, 121)
assert.equal(ns[steps].region, 'Flat band')
assert.equal(ns[0].region, 'Accumulation')
assert.equal(ns[2 * steps].region, 'Strong inversion')
assert.equal(new Set(ns.map((r) => r.region)).size, 5)
assert.equal(ns[steps].surfaceV, 0)
assert.equal(ns[steps].gate_C_m2, 0)
assert.equal(ns[steps].silicon_C_m2, 0)
assert.equal(ns[steps].iterations, 0)
close((m.n0_cm3 * m.p0_cm3) / constants.intrinsic_cm3 ** 2, 1, 1e-14)
close(m.p0_cm3 - m.n0_cm3, m.doping_cm3, 3)
close(m.debyeNm, 40.88454519, 1e-7)
close(m.thermalV, 0.025851999786, 1e-11)
close(m.cox_F_m2, 0.00230208883289, 1e-13)
close(material({ ...defaults, oxideNm: 30 }).cox_F_m2, cox / 2, 1e-16)
close(ns[steps].exact.cap_F_m2, 1 / (1 / cox + (m.debyeNm * 1e-9) / eps), 1e-14)
close(ns[steps].cap_F_m2, m.flatCap_F_m2, 1e-5 * cox)
close(reference(m, 1e-10).cap_F_m2, m.flatCap_F_m2, 1e-8 * cox)
close(
  reference(m, normal.sweep.thresholdV - defaults.flatBandV).surfaceV,
  2 * m.phiV,
  1e-12,
)
assert.equal(normal.sweep.summary.flagged, 40)
const mirror = packet({ ...defaults, substrate: 'n', flatBandV: 0.3 }, 20)
close(
  mirror.sweep.thresholdV - 0.3,
  -(normal.sweep.thresholdV - defaults.flatBandV),
  1e-12,
)
for (const [i, r] of ns.entries()) {
  const opposite = mirror.sweep.rows[ns.length - 1 - i]
  close(r.gateV, defaults.flatBandV + (i - steps) * stepV, 1e-14)
  close(r.cap_F_m2, opposite.cap_F_m2, 1e-10 * cox)
  close(r.surfaceV, -opposite.surfaceV, 1e-10)
  close(r.gate_C_m2, -opposite.gate_C_m2, 1e-12)
  assert.equal(r.region, opposite.region)
  if (i > 0) {
    assert(r.gate_C_m2 > ns[i - 1].gate_C_m2)
    assert(r.surfaceV > ns[i - 1].surfaceV)
  }
}
// Check physical Gauss balance and differential flux at every control volume.
function profileChecks(result) {
  const { profile, point, centered_F_m2 } = result.selected
  const mat = result.sweep.material
  const potential = profile.map((p) => p.potentialV),
    slope = profile.map((p) => p.response)
  const x = profile.map((p) => p.depthNm * 1e-9)
  const flux = (values, i) =>
    (eps * (values[i] - values[i + 1])) / (x[i + 1] - x[i])
  const cap = mat.cox_F_m2
  const N = result.stack.cells
  assert.equal(profile.length, N + 1)
  assert.equal(potential[N], 0)
  assert.equal(slope[N], 0)
  assert.equal(x[0], 0)
  close(x[N], mat.debyeNm * 32e-9, 1e-16)
  close(point.surfaceV, potential[0], 1e-15)
  close(profile[0].field_V_m * eps, point.gate_C_m2, 1e-15)
  close(profile[N].field_V_m * eps, -point.back_C_m2, 1e-15)
  close(centered_F_m2, point.cap_F_m2, 2e-7 * cap)
  close(point.cap_F_m2, cap * (1 - slope[0]), 1e-14)
  let integrated = 0
  for (let i = 0; i < N; i++) {
    const p = profile[i]
    const width = (x[i + 1] - x[Math.max(0, i - 1)]) / 2
    assert(x[i + 1] > x[i])
    assert(slope[i] >= 0 && slope[i] <= 1)
    assert(slope[i] >= slope[i + 1])
    close(
      (p.electrons_cm3 * p.holes_cm3) / constants.intrinsic_cm3 ** 2,
      1,
      1e-13,
    )
    const right = flux(potential, i)
    const left = i > 0 ? flux(potential, i - 1) : point.gate_C_m2
    integrated += p.density_C_m3 * width
    close(right - left, p.density_C_m3 * width, 1e-8 * mat.chargeScale)
    const diff = flux(slope, i) - (i > 0 ? flux(slope, i - 1) : point.cap_F_m2)
    const derivative =
      (-constants.q_C * 1e6 * (p.electrons_cm3 + p.holes_cm3)) / mat.thermalV
    close(diff, derivative * slope[i] * width, 1e-10)
  }
  close(integrated, point.silicon_C_m2, 1e-14)
  close(point.gate_C_m2 + integrated + point.back_C_m2, 0, 3e-12)
  const warm = result.sweep.rows[result.selected.index]
  close(warm.cap_F_m2, point.cap_F_m2, 2e-9 * cap)
  close(warm.surfaceV, point.surfaceV, 1e-10)
}
const extreme = packet(
  { ...defaults, logDoping: 14, oxideNm: 5, cells: 96, flatBandV: -0.5 },
  0,
)
const flat = packet(
  {
    ...defaults,
    substrate: 'n',
    logDoping: 17,
    oxideNm: 30,
    cells: 768,
    flatBandV: 0.5,
  },
  steps,
)
for (const [name, report] of Object.entries({
  normal,
  mirror,
  extreme,
  flat,
})) {
  profileChecks(report)
  assert(report.sweep.summary.maxBalance_C_m2 < 3e-12)
  assert(report.sweep.summary.maxResidual < 1e-8)
  assert(report.sweep.summary.maxIterations <= 8)
  const relative = (96 / report.stack.cells) ** 2
  assert(report.sweep.summary.maxCapFraction < 0.0005 * relative)
  assert(report.sweep.summary.maxSurfaceV < 0.00025 * relative)
  for (const r of report.sweep.rows) {
    assert(r.cap_F_m2 > 0 && r.cap_F_m2 < report.sweep.material.cox_F_m2)
    close(r.gate_C_m2 + r.silicon_C_m2 + r.back_C_m2, r.balance_C_m2, 1e-17)
  }
  if (process.argv[2])
    writeFileSync(join(process.argv[2], name + '.json'), JSON.stringify(report))
}
// Doubling the mesh should reduce the default error approximately fourfold.
const refine = normal.selected.refinement
assert.deepEqual(
  refine.map((r) => r.cells),
  meshes,
)
for (const key of ['surfaceV', 'cap_F_m2']) {
  const errors = refine.map((r) => Math.abs(r[key] - r.exact[key]))
  for (let j = 1; j < errors.length; j++)
    close(errors[j - 1] / errors[j], 4, 0.06)
}
for (const changes of [
  { substrate: 'x' },
  { oxideNm: 0 },
  { oxideNm: NaN },
  { logDoping: 17.5 },
  { logDoping: 13 },
  { logDoping: Infinity },
  { flatBandV: -1 },
  { cells: 0 },
  { cells: 97 },
  { cells: '96' },
])
  assert.throws(() => sweep({ ...defaults, ...changes }))
for (const index of [-1, 121, 0.25, NaN])
  assert.throws(() => inspect(defaults, index))
for (const offset of [-2, 2, Infinity, NaN])
  assert.throws(() => bias(defaults, offset))
console.log(
  'Passed MOS flat-band, reflection, charge, differential response, sweep, refinement and guard checks.',
)
