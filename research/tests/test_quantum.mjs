import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import {
  calculate,
  convergence,
  defaults,
  densityChoice,
  density,
  densityCSV,
  edges,
  heatCapacity,
  initial,
  packet,
  pathCSV,
  referencePacket,
  referenceResult,
  reopen,
  reopenReference,
  valley,
} from '../../apps/web/src/app/dashboard/research/quantumModel.ts'

const atlas = (name) =>
  JSON.parse(
    readFileSync('services/analysis/app/research/atlas/' + name + '.json'),
  )
const data = atlas('quantum')
const close = (x, y, tol = 1e-9) =>
  assert.ok(Math.abs(x - y) < tol, x + ' ≠ ' + y)
const basic = packet(data, initial)
const alternate = packet(data, {
  ...defaults(data),
  displacement: 1,
  sigmaMeV: 40,
  sigmaTHz: 0.05,
  temperature: 500,
  mass_u: 30,
  toleranceMeV: 50,
})
const references =
  data.references?.map((cell, i) =>
    referencePacket(data, cell, i === 0 ? 40 : 400, 5),
  ) ?? []
const original = { ...data }
delete original.refinement
delete original.references
const legacy = packet(original, initial)
if (process.argv.includes('--emit')) {
  await new Promise((resolve) => {
    process.stdout.write(
      JSON.stringify([basic, alternate, legacy, ...references]),
      resolve,
    )
  })
  process.exit(0)
}
const { electronic, path } = data
const result = basic.calculation,
  other = alternate.calculation
assert.deepEqual([result.edge.vbm, result.edge.cbm], [27, 53])
close(result.edge.gap_eV, 0.6048739)
close(result.edge.direct_eV, 2.549923)
close(result.meshEdge.gap_eV, 0.6050441)
close(result.bands[27][3], 0)
for (const spectrum of [result, other]) {
  close(spectrum.electronic.integral, 16)
  close(spectrum.vibrational.integral, 6)
  assert.ok(
    spectrum.valley.every(
      (f) => f && f.fraction > 0.7 && f.fraction < 1 && f.longitudinal_me > 0,
    ),
  )
  assert.deepEqual(
    spectrum.convergence.slice(0, 5).map((v) => v.changed),
    ['Reference', 'Cutoff', 'Cutoff', 'k mesh', 'k mesh'],
  )
  assert.equal(spectrum.convergence[4].within, false)
}
assert.deepEqual(
  other.edge,
  edges(densityChoice(data, alternate.settings.densityMesh).bands.eV),
)
assert.ok(data.refinement)
{
  assert.equal(defaults(data).densityMesh, 28)
  assert.deepEqual(
    result.refinement.paired.map((row) => row.mesh),
    [8, 12, 16, 20, 24, 28],
  )
  assert.deepEqual(
    result.refinement.cutoffs.map((row) => row.cutoff_eV),
    [300, 400, 500],
  )
  assert.ok(result.refinement.cutoffs.at(-1).within)
  assert.equal(result.convergence.find((row) => row.mesh === 14).within, true)
  assert.equal(result.convergence.find((row) => row.mesh === 16).within, false)
  assert.equal(result.convergence.length, 15)
  assert.deepEqual(
    result.convergence.slice(-4).map((row) => row.within),
    [false, true, true, true],
  )
  close(result.convergence.at(-1).delta_gap_meV, 1.4736)
  close(other.edge.gap_eV, 0.6055931)
  close(other.edge.direct_eV, 2.5506428)
  close(other.meshEdge.gap_eV, 0.6073234)
  close(result.refinement.paired.at(-1).maxShift_meV, 0.0211)
  close(result.refinement.paired.at(-1).delta_gap_meV, 0.008)
  assert.deepEqual(
    result.refinement.valley.map((row) => row.samples),
    [32, 63, 125, 249],
  )
  const densest = result.refinement.valley.at(-1)
  assert.equal(densest.edge.cbm, 208)
  close(densest.fits[1].longitudinal_me, 0.958088, 1e-6)
  close(densest.fits[1].fraction, 0.839016, 1e-6)
  let previous = Infinity
  for (const row of result.refinement.valley) {
    assert.ok(row.edge.gap_eV <= previous)
    assert.ok(
      row.fits.every(
        (fit) =>
          fit &&
          fit.fraction > 0.8 &&
          fit.fraction < 0.9 &&
          fit.longitudinal_me > 0,
      ),
    )
    previous = row.edge.gap_eV
  }
  for (const point of result.refinement.paired) {
    const choice = densityChoice(data, point.mesh)
    const selected = calculate(data, { ...initial, densityMesh: point.mesh })
    assert.equal(selected.edge.gap_eV, point.gap_eV)
    assert.equal(selected.edge.direct_eV, point.direct_eV)
    if (point.mesh > 8) {
      assert.ok(point.maxShift_meV >= point.rmsShift_meV)
      assert.equal(choice.dos, choice.source)
    } else {
      assert.equal(point.maxShift_meV, null)
      assert.notEqual(choice.dos, choice.source)
    }
    close(selected.electronic.integral, 16)
    assert.deepEqual(selected.meshEdge, edges(choice.dos.eV))
    assert.equal(selected.heat_J_molK, result.heat_J_molK)
  }
  assert.deepEqual(
    references.map((row) => row.cell.source.id),
    ['JVASP-8158', 'JVASP-91'],
  )
  for (const [i, run] of references.entries()) {
    const { result, cell } = run
    const raw = JSON.stringify(run)
    assert.deepEqual(reopenReference(data, raw), { index: i, ...run.settings })
    assert.throws(() => reopen(data, raw))
    assert.throws(() => reopenReference(data, JSON.stringify(basic)))
    assert.deepEqual(result.edge, edges(cell.bands.eV))
    assert.deepEqual(result.meshEdge, edges(cell.runs.at(-1).eV))
    close(result.edge.gap_eV, [1.369124, 4.1237664][i])
    close(result.edge.direct_eV, [4.5213768, 5.5864336][i])
    assert.equal(result.convergence.at(-1).within, i === 0)
    close(result.electronic.integral, 16)
    assert.ok(
      pathCSV(cell, result)
        .trim()
        .split('\n')
        .every((row) => row.split(',').length === 12),
    )
    assert.ok(
      densityCSV(result)
        .trim()
        .split('\n')
        .every((row) => row.split(',').length === 2),
    )
    const tampered = structuredClone(run)
    tampered.cell.source.gap += 0.01
    assert.throws(() => reopenReference(data, JSON.stringify(tampered)))
    tampered.cell = cell
    tampered.result.electronic.perUnit[400] += 0.1
    assert.throws(() => reopenReference(data, JSON.stringify(tampered)))
    assert.throws(() => referenceResult(cell, 30, 5))
    assert.throws(() => referenceResult(cell, 140, 0))
  }
}
assert.equal(result.convergence[3].within, false)
const relaxed = convergence(electronic.runs, 100)
assert.equal(relaxed.at(-1).within, true)
assert.equal(
  convergence([electronic.runs[0], electronic.runs.at(-1)], 10)[1].within,
  null,
)
const isotopic = calculate(data, { ...initial, mass_u: 30 })
close(
  isotopic.frequencies_THz[27][5] / result.frequencies_THz[27][5],
  Math.sqrt(28.085 / 30),
)
assert.deepEqual(isotopic.bands, result.bands)
for (const [i, direction] of result.acoustic.entries()) {
  assert.equal(direction.direction, ['Γ–L', 'Γ–X'][i])
  for (const [j, speed] of direction.speeds_km_s.entries()) {
    assert.ok(speed > 0)
    close(isotopic.acoustic[i].speeds_km_s[j] / speed, Math.sqrt(28.085 / 30))
  }
}
const broad = calculate(data, { ...initial, sigmaMeV: 400, sigmaTHz: 0.6 })
close(result.heat_J_molK ?? 0, broad.heat_J_molK ?? 0)
assert.deepEqual(broad.bands, result.bands)
close(broad.electronic.integral, 16)
close(broad.vibrational.integral, 6)
const csv = pathCSV(data, result).trim().split('\n')
assert.equal(csv.length, path.fractional.length + 1)
for (const line of csv.slice(1)) {
  assert.equal(line.split(',').length, 18)
  assert.ok(line.split(',').map(Number).every(Number.isFinite))
}
const dos = densityCSV(result).trim().split('\n')
assert.equal(
  dos.length,
  1 + Math.max(result.electronic.grid.length, result.vibrational.grid.length),
)
assert.ok(dos.every((row) => row.split(',').length === 4))
for (const run of [basic, alternate, legacy]) {
  const raw = JSON.stringify(run)
  assert.ok(raw.length < 2 * 1024 * 1024)
  assert.deepEqual(reopen(data, raw), run.settings)
}
for (const change of [
  (p) => (p.settings.displacement = 4),
  (p) => (p.settings.densityMesh = 10),
  (p) => (p.settings.densityMesh = '8'),
  (p) => (p.settings.temperature = '300'),
  (p) => (p.settings.sigmaMeV = 0),
  (p) => (p.settings.mass_u = 26.99),
  (p) => (p.atlas.electronic.bands.eV[0][0] += 1e-9),
  (p) => p.atlas.phonons[0].runs.pop(),
  (p) => (p.calculation.electronic.integral = 8),
  (p) => (p.calculation.convergence[0].within = true),
  (p) => (p.calculation.heat_J_molK = 200),
  (p) => (p.calculation.valley[0].longitudinal_me = 0),
  (p) => (p.calculation.acoustic[0].speeds_km_s[1] = 0),
]) {
  const altered = structuredClone(basic)
  change(altered)
  assert.throws(() => reopen(data, JSON.stringify(altered)))
}
assert.throws(() => reopen(data, ' '.repeat(2 * 1024 * 1024 + 1)))
for (const group of Object.values(atlas('electronic')))
  for (const record of Object.values(group)) {
    const measured = edges(record.edges_eV)
    close(measured.gap_eV, record.gap_eV, 1e-7)
    close(measured.direct_eV, record.direct_eV, 1e-7)
  }
assert.throws(() => density([[0], [1]], [0.4, 0.5], 0.1, 2))
assert.throws(() => density([[0], [1]], [-1, 2], 0.1, 2))
assert.throws(() => density([[0], [1]], [0.5, 0.5], 0, 2))
assert.throws(() => edges([[1, 2, 3, 4, 2, 3, 4, 5]]))
assert.throws(() => edges([[1, 2, 3, 4, 5, 6, 7, NaN]]))
assert.equal(valley(path, electronic.bands.eV, 8), null)
const single = Array(6).fill(1)
close(heatCapacity([single], [1], 1e7), 3 * 8.31446261815324)
close(heatCapacity([Array(6).fill(0)], [1], 200), 3 * 8.31446261815324)
close(heatCapacity([single], [1], 1e-4), 0)
assert.equal(heatCapacity([[-1, ...single.slice(1)]], [1], 200), null)
assert.throws(() => heatCapacity([single], [1], 0))
const equal = density([[2], [2]], [0.25, 0.75], 0.1, 2)
close(equal.integral, 2)
close(equal.perUnit[400], 2 / (Math.sqrt(2 * Math.PI) * 0.1))
console.log(
  'Verified silicon spectra, DOS sums, valley fits, sensitivity, heat capacity, exports and stored GPAW edges.',
)
