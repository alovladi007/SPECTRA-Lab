// Arithmetic and simulation controls only. No empirical C–V readings.
import assert from 'node:assert/strict'
import { test } from 'node:test'
import {
  capColumn,
  compareCV,
  comparisonPacket,
  maxBytes,
  parseCV,
} from '../../apps/web/src/app/dashboard/research/tcadCompare.ts'
import {
  caution,
  defaults,
  packet,
} from '../../apps/web/src/app/dashboard/research/tcadModel.ts'

const header = 'gate_V,cap_F_m2'
const close = (a, b, tol = 1e-14) =>
  assert.ok(Math.abs(a - b) <= tol, a + ' vs ' + b)
// Linear control, C/A = (V + 2) × 10⁻³ F/m². The last node trips the warning.
const line = [-1, 0, 1].map((gateV) => ({
  gateV,
  cap_F_m2: (gateV + 2) * 1e-3,
  occupancy: gateV === 1 ? caution : 0,
}))
const compare = (text) =>
  compareCV(parseCV(header + '\n' + text), line, caution)

test('voltage units, density units and total capacitance with explicit area', () => {
  for (const [key, raw, area] of [
    ['cap_F_m2', 0.002],
    ['cap_fF_um2', 2],
    ['cap_uF_cm2', 0.2],
    ['cap_nF_cm2', 200],
    ['cap_F', 2e-12, '1000'],
    ['cap_nF', 0.002, '1000'],
    ['cap_pF', 2, '1000'],
    ['cap_fF', 2000, '1000'],
  ]) {
    const text = '\uFEFFgate_mV, ' + key + '\r\n +5.0e2, ' + raw + '\r\n'
    const parsed = parseCV(text, area)
    assert.equal(parsed.units.capacitance, key)
    assert.equal(parsed.units.area_um2, area ? 1000 : null)
    assert.equal(parsed.passes[0].rows[0].gateV, 0.5)
    close(parsed.passes[0].rows[0].measured_F_m2, 0.002, 1e-18)
    assert.equal(capColumn(text).total, Boolean(area))
  }
  assert.equal(parseCV(header + '\n.2,1e-3', '25').units.area_um2, null)
  for (const area of ['', '0', '-2', '1e-320', 'NaN', '0x32', '5 mm2'])
    assert.throws(() => parseCV('gate_V,cap_pF\n0,1', area), /area/)
})

test('strict numeric grammar, headers, column counts and size limits', () => {
  for (const invalid of [
    '',
    header,
    'bias,cap_F_m2\n0,1',
    'gate_V,cap\n0,1',
    'gate_V,cap_pf\n0,1',
    'gate_V,cap_F_m2,other\n0,1,2',
    ...[
      '0',
      '0,1,2',
      '\n0,1',
      '0,1\n\n',
      '0,',
      ' ,1',
      '0,0x01',
      '0,NaN',
      'Infinity,1',
      '0,-Infinity',
      '0,1e-777',
      '0,1e888',
      '0,1e307',
      '2V,1',
      '0,=SUM()',
      '0,1_000',
      '0,"1.0"',
      '0,1 2',
      '0,1;2',
    ].map((v) => header + '\n' + v),
    header + ',sweep\n0,1,up',
    header + '\n' + '0,1\n'.repeat(5001),
    ' '.repeat(maxBytes + 1),
    header + '\n' + '0,1\n1,1\n'.repeat(80),
  ])
    assert.throws(() => parseCV(invalid))
  assert.throws(() => parseCV('gate_mV,cap_F_m2\n5e-324,1'), /unit conversion/)
  assert.throws(() => parseCV('gate_V,cap_F\n0,1e300', '1'), /unit conversion/)
  const full = compare('0,0.002\n'.repeat(5000)).sweeps[0]
  assert.equal(full.rows.length, 5000)
  assert.equal(full.stats.distinctBiases, 1)
  assert.equal(full.stats.rmse_F_m2, 0)
})

test('interpolation, exact endpoints, warning flags and strict domain', () => {
  const result = compare(
    '-1.0000000000000002,1\n-1,0.001\n-.5,0.0015\n0,.002\n0.25,0.00225\n1,0.003\n1.0000000000000002,1',
  )
  assert.deepEqual(result.domain_V, [-1, 1])
  const s = result.sweeps[0]
  assert.equal(s.outsideRows, 2)
  assert.equal(s.matchedRows, 5)
  assert.deepEqual(s.matchedRange_V, [-1, 1])
  assert.equal(s.cautionRows, 2)
  for (const i of [0, 6]) {
    assert.equal(s.rows[i].estimate, null)
    assert.equal(s.rows[i].residual_F_m2, null)
  }
  assert.deepEqual(s.rows[1].estimate.bracket_V, [-1, -1])
  assert.deepEqual(s.rows[2].estimate.bracket_V, [-1, 0])
  assert.deepEqual(s.rows[3].estimate.bracket_V, [0, 0])
  assert.deepEqual(s.rows[4].estimate.bracket_V, [0, 1])
  assert.deepEqual(s.rows[5].estimate.bracket_V, [1, 1])
  close(s.stats.rmse_F_m2, 0, 1e-18)
  const outside = compare('4,1\n5,1').sweeps[0]
  assert.equal(outside.matchedRange_V, null)
  assert.equal(outside.stats, null)
  assert.equal(outside.outsideRows, 2)
  for (const invalid of [
    line.slice(0, 1),
    line.slice().reverse(),
    [...line, line[2]],
    [line[0], { ...line[1], cap_F_m2: NaN }],
  ])
    assert.throws(() => compareCV(parseCV(header + '\n0,1'), invalid, caution))
})

test('signed errors give one vote to each distinct bias without censoring nonpositive readings', () => {
  const s = compare('-1,0\n0,.003\n0.0,.005\n1,.003\n2,1').sweeps[0]
  assert.deepEqual(
    s.rows.map((r) => r.repeats),
    [1, 2, 2, 1, 1],
  )
  assert.equal(s.repeatedRows, 2)
  assert.equal(s.nonpositiveRows, 1)
  assert.equal(s.stats.distinctBiases, 3)
  assert.equal(s.matchedRows, 4)
  // Per-bias residuals are -1, +2, 0 fF/µm². The last row is outside.
  close(s.rows[0].residual_F_m2, -0.001)
  close(s.rows[2].residual_F_m2, 0.003)
  close(s.stats.mean_F_m2, 0.001 / 3)
  close(s.stats.mae_F_m2, 0.001)
  close(s.stats.rmse_F_m2, Math.sqrt(5 / 3) * 0.001)
  close(s.stats.maxAbs_F_m2, 0.002)
  const one = compare('0,-.001').sweeps[0]
  assert.equal(one.direction, 'constant')
  assert.equal(one.nonpositiveRows, 1)
  close(one.stats.mean_F_m2, -0.003)
})

test('turning rows are never dropped, pooled between directions or counted twice', () => {
  const s = compare(
    '-1,.001\n0,.002\n1,.003\n1,.005\n0,.004\n-1,.003\n0,.002',
  ).sweeps
  assert.deepEqual(
    s.map((p) => p.direction),
    ['forward', 'reverse', 'forward'],
  )
  assert.deepEqual(
    s.map((p) => p.rows.map((r) => r.line)),
    [[2, 3, 4], [5, 6, 7], [8]],
  )
  assert.deepEqual(
    s.map((p) => p.repeatedRows),
    [0, 0, 0],
  )
  close(s[0].stats.mean_F_m2, 0)
  close(s[1].stats.mean_F_m2, 0.002)
  const explicit = parseCV(
    header +
      ',sweep\n0,1,reverse\n-1,2,reverse\n-1,3,forward\n-1,4,forward\n1,5,forward',
  )
  assert.deepEqual(
    explicit.passes.map((p) => p.rows.length),
    [2, 3],
  )
  assert.throws(
    () => parseCV(header + ',sweep\n0,1,forward\n-1,2,forward'),
    /Line 3/,
  )
  assert.throws(
    () => parseCV(header + ',sweep\n0,1,reverse\n1,2,reverse'),
    /Line 3/,
  )
})

test('all 2,187 seven-reading paths on a three-voltage grid preserve order and monotonicity', () => {
  for (let code = 0; code < 3 ** 7; code++) {
    const volts = Array.from(
      { length: 7 },
      (_, i) => (Math.floor(code / 3 ** i) % 3) - 1,
    )
    const passes = compare(
      volts.map((v) => v + ',' + (v + 2) * 1e-3).join('\n'),
    ).sweeps
    assert.deepEqual(
      passes.flatMap((s) => s.rows.map((r) => r.line)),
      [2, 3, 4, 5, 6, 7, 8],
    )
    for (const pass of passes) {
      const biases = pass.rows.map((r) => r.gateV)
      assert.equal(pass.stats.rmse_F_m2, 0)
      assert.equal(pass.stats.distinctBiases, new Set(biases).size)
      for (let i = 1; i < biases.length; i++) {
        const step = biases[i] - biases[i - 1]
        if (step) assert.equal(pass.direction, step > 0 ? 'forward' : 'reverse')
      }
    }
  }
})

test('simulation-only round trip preserves the independent MOS packet and comparison metadata', () => {
  const sim = packet(defaults, 100)
  const before = JSON.stringify(sim)
  const text = [
    header,
    ...sim.sweep.rows.map((r) => r.gateV + ',' + r.cap_F_m2),
  ].join('\n')
  const report = JSON.parse(
    JSON.stringify(comparisonPacket(text, 'simulation-control.csv', '', sim)),
  )
  assert.equal(report.schema, 'spectra.mos-comparison.v1')
  assert.equal(report.input.csv, text)
  assert.equal(report.input.filename, 'simulation-control.csv')
  assert.deepEqual(report.simulation, JSON.parse(before))
  assert.equal(JSON.stringify(sim), before)
  const matched = report.comparison.sweeps[0]
  assert.equal(matched.stats.rmse_F_m2, 0)
  assert.equal(matched.matchedRows, 121)
  assert.equal(matched.cautionRows, sim.sweep.summary.flagged)
  const shifted = packet({ ...defaults, flatBandV: 0.5 }, 100)
  const second = comparisonPacket(text, null, '', shifted)
  assert.equal(second.input.origin, 'pasted CSV')
  assert.equal(second.comparison.sweeps[0].outsideRows, 26)
  assert.ok(second.comparison.sweeps[0].stats.rmse_F_m2 > 0)
  assert.throws(() =>
    comparisonPacket(text, null, '', {
      ...sim,
      constants: { ...sim.constants, kelvin: 301 },
    }),
  )
})
