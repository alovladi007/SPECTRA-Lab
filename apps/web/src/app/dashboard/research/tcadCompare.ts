import type { Bias } from './tcadModel'

// Numeric, unquoted CSV only. No guessing units from the size of a reading.
export const maxBytes = 512 * 1024
const maxRows = 5000
const maxSweeps = 128
export const capColumns = [
  { header: 'cap_F_m2', label: 'F/m²', factor: 1, total: false },
  { header: 'cap_fF_um2', label: 'fF/µm²', factor: 1e-3, total: false },
  { header: 'cap_uF_cm2', label: 'µF/cm²', factor: 1e-2, total: false },
  { header: 'cap_nF_cm2', label: 'nF/cm²', factor: 1e-5, total: false },
  // Total capacitance in pF divided by gate area in µm² gives F/m².
  { header: 'cap_pF', label: 'pF', factor: 1, total: true },
  { header: 'cap_nF', label: 'nF', factor: 1e3, total: true },
  { header: 'cap_fF', label: 'fF', factor: 1e-3, total: true },
  { header: 'cap_F', label: 'F', factor: 1e12, total: true },
] as const

export function capColumn(csv: string) {
  const name = csv.split('\n', 1)[0].split(',', 2)[1]?.trim()
  return capColumns.find((c) => c.header === name)
}

type Direction = 'forward' | 'reverse' | 'constant'
type Reading = {
  line: number
  gateV: number
  measured_F_m2: number
  label: 'forward' | 'reverse' | null
}
type Pass = { direction: Direction; rows: Reading[] }
type ModelPoint = Pick<Bias, 'gateV' | 'cap_F_m2' | 'occupancy'>

function decimal(value: string, name: string) {
  const v = value.trim()
  const result = Number(v)
  if (
    !/^[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$/.test(v) ||
    !Number.isFinite(result) ||
    (result === 0 && /[1-9]/.test(v.split(/[eE]/)[0]))
  )
    throw new Error(name + ' must be a finite decimal number.')
  return result
}

function separate(rows: Reading[]) {
  const passes: Pass[] = []
  for (const row of rows) {
    let pass = passes[passes.length - 1]
    const previous = pass?.rows[pass.rows.length - 1]
    if (!pass || (row.label && row.label !== pass.direction)) {
      pass = { direction: row.label ?? 'constant', rows: [] }
      passes.push(pass)
    } else if (previous.gateV !== row.gateV) {
      const direction = previous.gateV < row.gateV ? 'forward' : 'reverse'
      if (pass.direction === 'constant') pass.direction = direction
      if (pass.direction !== direction) {
        if (row.label)
          throw new Error(
            'Line ' + row.line + ' changes direction within a labeled sweep.',
          )
        // A single turning point stays with the incoming sweep. If the
        // instrument recorded it again, the repeat starts the returning sweep.
        let cut = pass.rows.length
        while (cut > 1 && pass.rows[cut - 2].gateV === previous.gateV) cut--
        pass = { direction, rows: pass.rows.splice(cut) }
        passes.push(pass)
      }
    }
    if (passes.length > maxSweeps)
      throw new Error(
        'More than 128 sweeps. Check the acquisition order or split the table.',
      )
    pass.rows.push(row)
  }
  return passes
}

export function parseCV(csv: string, area = '') {
  if (csv.length > maxBytes || new TextEncoder().encode(csv).length > maxBytes)
    throw new Error('Use a CSV of at most 512 KiB.')
  const lines = csv.replace(/^\uFEFF/, '').split(/\r?\n/)
  if (lines[lines.length - 1] === '') lines.pop()
  const headers =
    lines
      .shift()
      ?.split(',')
      .map((field) => field.trim()) ?? []
  const voltage = headers[0]
  const cap = capColumn(csv)
  const explicit = headers.length === 3 && headers[2] === 'sweep'
  if (
    (voltage !== 'gate_V' && voltage !== 'gate_mV') ||
    !cap ||
    (headers.length !== 2 && !explicit)
  )
    throw new Error(
      'Use a gate voltage header and a capacitance header with units. Only sweep may follow.',
    )
  if (!lines.length || lines.length > maxRows)
    throw new Error('Provide 1 to 5,000 data rows below the header.')
  if (cap.total && !area.trim())
    throw new Error(
      'Enter a positive gate area in µm² to convert total capacitance.',
    )
  const area_um2 = cap.total ? decimal(area, 'Gate area in µm²') : null
  if (area_um2 !== null && area_um2 <= 0)
    throw new Error('Gate area must be positive.')
  const scale = cap.factor / (area_um2 ?? 1)
  if (!Number.isFinite(scale) || scale === 0)
    throw new Error('Gate area is outside the supported numerical range.')
  const readings = lines.map((line, i): Reading => {
    const fields = line.split(',')
    const at = 'Line ' + (i + 2)
    if (fields.length !== headers.length)
      throw new Error(
        at + ' must have ' + headers.length + ' comma-separated fields.',
      )
    const label = explicit ? fields[2].trim() : null
    if (label !== null && label !== 'forward' && label !== 'reverse')
      throw new Error(at + ' needs forward or reverse in the sweep column.')
    const bias = decimal(fields[0], at + ' voltage')
    const value = decimal(fields[1], at + ' capacitance')
    const gateV = bias / (voltage === 'gate_V' ? 1 : 1000)
    const measured_F_m2 = value * scale
    // Leave enough headroom for row sums and the fF/µm² display conversion.
    if (
      !Number.isFinite(measured_F_m2 * maxRows * 1000) ||
      (value !== 0 && measured_F_m2 === 0) ||
      (bias !== 0 && gateV === 0)
    )
      throw new Error(
        at + ' is outside the supported numerical range after unit conversion.',
      )
    return { line: i + 2, gateV, measured_F_m2, label }
  })
  return {
    units: {
      voltage,
      capacitance: cap.header,
      area_um2,
      factorTo_F_m2: scale,
      sweepLabels: explicit,
    },
    passes: separate(readings),
  }
}

function predict(gateV: number, curve: readonly ModelPoint[], caution: number) {
  let low = 0
  let high = curve.length - 1
  if (gateV < curve[low].gateV || gateV > curve[high].gateV) return null
  while (high - low > 1) {
    const mid = (high + low) >> 1
    if (curve[mid].gateV <= gateV) low = mid
    else high = mid
  }
  const a = curve[low],
    b = curve[high]
  // Snap only in-domain roundoff near a simulated voltage, for example Vfb + iΔV.
  const tolerance = 4 * Number.EPSILON * Math.max(1, Math.abs(gateV))
  const node =
    Math.abs(gateV - a.gateV) <= tolerance
      ? a
      : Math.abs(gateV - b.gateV) <= tolerance
        ? b
        : null
  if (node)
    return {
      simulated_F_m2: node.cap_F_m2,
      bracket_V: [node.gateV, node.gateV],
      caution: node.occupancy >= caution,
    }
  const fraction = (gateV - a.gateV) / (b.gateV - a.gateV)
  return {
    simulated_F_m2: a.cap_F_m2 + fraction * (b.cap_F_m2 - a.cap_F_m2),
    bracket_V: [a.gateV, b.gateV],
    caution: Math.max(a.occupancy, b.occupancy) >= caution,
  }
}

function range(rows: { gateV: number }[]) {
  const values = rows.map((r) => r.gateV)
  return [Math.min(...values), Math.max(...values)]
}

function comparePass(
  pass: Pass,
  curve: readonly ModelPoint[],
  caution: number,
) {
  const counts = new Map<number, number>()
  for (const { gateV } of pass.rows)
    counts.set(gateV, (counts.get(gateV) ?? 0) + 1)
  const errors = new Map<number, number>()
  const rows = pass.rows.map((row) => {
    const { gateV, measured_F_m2 } = row
    const repeats = counts.get(gateV)!
    const estimate = predict(gateV, curve, caution)
    const residual_F_m2 = estimate
      ? measured_F_m2 - estimate.simulated_F_m2
      : null
    if (residual_F_m2 !== null)
      errors.set(gateV, (errors.get(gateV) ?? 0) + residual_F_m2 / repeats)
    return { ...row, repeats, estimate, residual_F_m2 }
  })
  const supported = rows.filter((r) => r.estimate)
  const values = [...errors.values()]
  const n = values.length
  return {
    direction: pass.direction,
    range_V: range(rows),
    matchedRange_V: supported.length ? range(supported) : null,
    matchedRows: supported.length,
    outsideRows: rows.length - supported.length,
    repeatedRows: rows.filter((r) => r.repeats > 1).length,
    nonpositiveRows: rows.filter((r) => r.measured_F_m2 <= 0).length,
    cautionRows: supported.filter((r) => r.estimate?.caution).length,
    stats: n
      ? {
          distinctBiases: n,
          mean_F_m2: values.reduce((s, v) => s + v, 0) / n,
          mae_F_m2: values.reduce((s, v) => s + Math.abs(v), 0) / n,
          rmse_F_m2: Math.hypot(...values) / Math.sqrt(n),
          maxAbs_F_m2: Math.max(...values.map(Math.abs)),
        }
      : null,
    rows,
  }
}

export type SweepComparison = ReturnType<typeof comparePass>
export function compareCV(
  input: ReturnType<typeof parseCV>,
  curve: readonly ModelPoint[],
  caution: number,
) {
  if (
    !Number.isFinite(caution) ||
    caution <= 0 ||
    curve.length < 2 ||
    curve.some(
      (point, i) =>
        !Number.isFinite(point.gateV) ||
        !Number.isFinite(point.occupancy) ||
        !Number.isFinite(point.cap_F_m2) ||
        point.cap_F_m2 <= 0 ||
        (i > 0 && point.gateV <= curve[i - 1].gateV),
    )
  )
    throw new Error('A finite, increasing simulated gate sweep is required.')
  return {
    domain_V: [curve[0].gateV, curve[curve.length - 1].gateV],
    units: input.units,
    sweeps: input.passes.map((pass) => comparePass(pass, curve, caution)),
  }
}

// Preserve the independent simulation packet intact for the existing Python replay.
export function comparisonPacket(
  csv: string,
  filename: string | null,
  area: string,
  simulation: ReturnType<typeof import('./tcadModel').packet>,
) {
  if (simulation.constants.kelvin !== 300)
    throw new Error('Expected a 300 K MOS simulation.')
  const comparison = compareCV(
    parseCV(csv, area),
    simulation.sweep.rows,
    simulation.caution,
  )
  return {
    schema: 'spectra.mos-comparison.v1',
    input: {
      origin: filename === null ? 'pasted CSV' : 'local CSV file',
      filename,
      csv,
      declaredConditions:
        'Quasi-static C–V at 300 K. Conditions supplied by the user and not independently verified.',
    },
    method: {
      interpolation:
        'Piecewise linear on the simulated gate-voltage grid. No extrapolation. Caution if either bracketing node reaches the Boltzmann warning threshold.',
      sweeps:
        'Acquisition order. Labeled runs or inferred changes of direction. At an inferred reversal the first turning sample stays with the incoming sweep and repeats start the return.',
      residual: 'Input minus simulated capacitance per area in F/m².',
      statistics:
        'Separate sweeps. Each distinct in-domain bias gets one vote using its mean residual. Nonpositive readings are retained. No fit or uncertainty weights.',
    },
    limitations:
      'Ideal equilibrium model. No hysteresis, traps, parasitics or frequency response. Descriptive comparison only. No calibration or independent device validation.',
    simulation,
    comparison,
  }
}
