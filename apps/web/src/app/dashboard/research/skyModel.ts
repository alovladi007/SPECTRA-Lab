// Local IC-CAP analysis. Keep terminal signs and the exact shared voltage tuples.
type Axis = 'VD' | 'VG'
export type Block = {
  axis: Axis
  held: number
  body: number
  v: number[]
  ID: number[]
  IG: number[]
  IB: number[] | null
}
export type Modes = { n: number; k: number[]; share: number[]; rms: number[] }
type Trial = {
  total: number
  n: number
  strata: number
  same: number
  expected: number
  above: number
  replicates: number
  permuted95: number
  predictive_n: number
  median_gain: number
  control_gain: number
  improved: number
  control_improved: number
}
type Across = { n: number; median: number[]; improved: number }
export type SkyPair = { id: number; files: [string, string] }
export type Sky = {
  revision: string
  sha256: string
  examples: SkyPair[]
  pairs: {
    path: string
    hashes: string[]
    points: number
    crossings: number
    modes: Modes | null
    gain: number | null
  }[]
  counts: { points: number; readings: number; blocks: number }
  results: Record<'primary' | 'body' | 'linear' | 'trim4' | 'on', Trial>
  transfer: { overall: Across; families: Record<string, Across> }
  bands: {
    n: number
    sign: number
    median_A: number
    median_relative: number
    p95_relative: number
  }[]
}
const number = (s: string) => {
  if (
    !/^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$/.test(s) ||
    !Number.isFinite(Number(s)) ||
    Math.abs(Number(s)) > 1e5
  )
    throw Error('Invalid value or instrument range.')
  return Number(s)
}
export function parseMdm(text: string, axis: Axis): Block[] {
  if (text.length > 1600000) throw Error('Each MDM file must be under 1.6 MB.')
  const [header, ...parts] = text.split('BEGIN_DB')
  if (
    !header.trim().endsWith('END_HEADER') ||
    !parts.length ||
    parts.length > 100
  )
    throw Error('Expected IC-CAP header and 1–100 blocks.')
  const other = axis === 'VD' ? 'VG' : 'VD'
  return parts.map((part) => {
    const segments = part.split('#')
    if (segments.length !== 2 || !part.trim().endsWith('END_DB'))
      throw Error('Missing measurement table or block terminator.')
    const fixed = new Map<string, number>()
    for (const line of segments[0].trim().split(/\r?\n/)) {
      const [key, k, v, ...extra] = line.trim().split(/\s+/)
      if (
        key !== 'ICCAP_VAR' ||
        extra.length ||
        fixed.has(k) ||
        ![other, 'VS', 'VB', 'SUB'].includes(k)
      )
        throw Error('Unsupported voltage declaration.')
      fixed.set(k, number(v))
    }
    if (
      !fixed.has('VB') ||
      !fixed.has(other) ||
      fixed.get('VS') !== 0 ||
      (fixed.get('SUB') ?? 0) !== 0
    )
      throw Error(
        'Expected grounded source, body bias and a fixed gate or drain voltage.',
      )
    const [head, ...rows] = segments[1]
      .trim()
      .split(/\r?\n/)
      .filter((l) => l.trim())
    const cols = head.trim().split(/\s+/)
    if (
      rows.pop()?.trim() !== 'END_DB' ||
      cols[0] !== axis ||
      !['ID IG', 'IB ID IG'].includes(cols.slice(1).sort().join(' '))
    )
      throw Error('Expected ' + axis + ' with ID and IG, plus optional IB.')
    if (rows.length < 16 || rows.length > 4096)
      throw Error('Expected 16–4096 points per sweep.')
    const data = rows.map((l) => {
      const cells = l.trim().split(/\s+/)
      if (cells.length !== cols.length) throw Error('Incorrect column count.')
      return cells.map(number)
    })
    const read = (col: string) => {
      const k = cols.indexOf(col)
      return data.map((r) => r[k])
    }
    const v = read(axis),
      step = v[1] - v[0]
    if (
      !step ||
      v.some((x, i) => {
        if (!i) return false
        const diff = x - v[i - 1]
        return (
          Math.sign(diff) !== Math.sign(step) || Math.abs(diff - step) > 1e-9
        )
      })
    )
      throw Error('Use a uniformly spaced monotone sweep.')
    return {
      axis,
      v,
      body: fixed.get('VB')!,
      held: fixed.get(other)!,
      ID: read('ID'),
      IG: read('IG'),
      IB: cols.includes('IB') ? read('IB') : null,
    }
  })
}
function table(rows: Block[]) {
  const t = new Map<string, number>()
  for (const b of rows)
    b.v.forEach((v, i) => {
      const k = [b.body, ...(b.axis === 'VD' ? [b.held, v] : [v, b.held])].join(
        ',',
      )
      if (t.has(k))
        throw Error(
          'Repeated voltages within one file. Separate replicates first.',
        )
      t.set(k, b.ID[i])
    })
  return t
}
const dot = (x: number[], y: number[]) => x.reduce((s, v, i) => s + v * y[i], 0)
const avg = (x: number[]) => x.reduce((s, v) => s + v, 0) / x.length
function residual(y: number[]) {
  const t = y.map((_, i) => i - (y.length - 1) / 2),
    mu = avg(y),
    v = avg(t.map((x) => x * x))
  const q = t.map((x) => x * x - v),
    z = y.map((x) => x - mu)
  const a = dot(z, t) / dot(t, t),
    b = dot(z, q) / dot(q, q)
  return z.map((x, i) => x - a * t[i] - b * q[i])
}
function spectrum(x: number[]) {
  const power = []
  for (let k = 1; k <= x.length / 2; k++) {
    let a = 0,
      b = 0
    for (let i = 0; i < x.length; i++) {
      const phi = (2 * Math.PI * i * k) / x.length
      a += x[i] * Math.cos(phi)
      b += x[i] * Math.sin(phi)
    }
    power.push(a * a + b * b)
  }
  const energy = power.reduce((s, v) => s + v, 0)
  if (energy < 1e-20) return null
  const top = Math.max(...power)
  return {
    k: power.indexOf(top) + 1,
    share: top / energy,
    power: power.map((x) => x / energy),
  }
}
// Standardized, two-variable ridge regression. Fit using only the first
// half. A separate quadratic defines the held-out residual in each channel.
function predict(channels: number[][]) {
  const n = Math.floor(channels[0].length / 2)
  const [id, ig, ib] = channels.map((x) => residual(x.slice(0, n)))
  const [d, g, b] = channels.map((x) => residual(x.slice(n)))
  const sg = Math.sqrt(dot(ig, ig)),
    sb = Math.sqrt(dot(ib, ib))
  if (Math.min(sg, sb, Math.sqrt(dot(d, d))) < 1e-9) return null
  const c = dot(ig, ib) / sg / sb,
    gg = dot(id, ig) / sg,
    bb = dot(id, ib) / sb
  const diag = 1.05,
    det = diag ** 2 - c * c
  const wg = (diag * gg - c * bb) / det / sg,
    wb = (diag * bb - c * gg) / det / sb
  const predicted = g.map((v, i) => wg * v + wb * b[i])
  const err = d.map((v, i) => v - predicted[i])
  return {
    gain: 1 - dot(err, err) / dot(d, d),
    predicted,
    held: d,
    gateWeight: wg,
    bodyWeight: wb,
  }
}
export function inspectBlock(b: Block) {
  const signals = [b.ID, b.IG, ...(b.IB ? [b.IB] : [])].map((a) =>
    a.slice(2, -2).map((x) => x * 1e9),
  )
  const traces = signals.map(residual)
  const peaks = traces.map(spectrum)
  const rms = traces.map((x) => Math.sqrt(dot(x, x) / x.length))
  return { traces, peaks, rms, prediction: b.IB ? predict(signals) : null }
}
export function skyPair(files: [string, string]) {
  const output = parseMdm(files[0], 'VD'),
    transfer = parseMdm(files[1], 'VG')
  const a = table(output),
    b = table(transfer)
  const intersections = []
  for (const [k, id] of a) {
    const second = b.get(k)
    if (second === undefined) continue
    const [vb, vg, vd] = k.split(',').map(Number)
    intersections.push({
      vb,
      vg,
      vd,
      output: id,
      transfer: second,
      difference: id - second,
    })
  }
  if (!intersections.length) throw Error('No common voltage tuples found.')
  return { output, transfer, intersections, points: a.size + b.size }
}

type Result = {
  n: number
  layouts: number
  gain: number
  control: number
  own: number
  improved: number
}
type LayoutRow = {
  family: string
  specimen: string
  layout: string
  calibration: number | null
  zero_peak: boolean
  lags: number
  other_layouts: number
  coefficients: [number, number]
  gain: number
  roll: number
  own: number
}
type Diagnostic = {
  n: number
  improved: number
  severe: number
  zero_peak: number
  expected_peak: number
  worst_ratio: number
  median_gain: number
}
export type LayoutTest = {
  diagnostic: Record<'all' | 'passes' | 'flagged', Diagnostic>
  overall: Result
  families: Record<string, Result>
  interval: number[]
  records: LayoutRow[]
  length_sensitivity: { overall: Result }
}
function reconstruct(blocks: Block[], row: LayoutRow, calibration: boolean) {
  const block = blocks.find(
    (b) => b.held === 0 && (calibration ? b.body === 0 : b.body !== 0),
  )
  if (!block || !block.IB) throw Error('Missing body comparison')
  const [d, g, b] = [block.ID, block.IG, block.IB].map((v) =>
    residual(v.slice(2, -2).map((x) => x * 1e9)),
  )
  const predicted = b.map(
    (u, i) => row.coefficients[0] * u + row.coefficients[1] * g[i],
  )
  const diff = d.map((v, i) => v - predicted[i])
  const gain = 1 - dot(diff, diff) / dot(d, d)
  const expected = calibration ? row.calibration : row.gain
  if (
    expected === null ||
    !Number.isFinite(gain) ||
    Math.abs(gain - expected) > 1e-6 * Math.max(1, Math.abs(gain))
  )
    throw Error('Independent transfer calculation disagreed.')
  return {
    row,
    actual: d,
    predicted,
    gain,
    body: block.body,
    drain: block.v.slice(2, -2),
  }
}

export function transferTrace(blocks: Block[], row: LayoutRow) {
  const before =
    row.calibration === null ? null : reconstruct(blocks, row, true)
  const after = reconstruct(blocks, row, false)
  const { actual: d, predicted: p } = after
  const norm = Math.sqrt(dot(d, d) * dot(p, p))
  const zero = dot(d, p)
  let best = norm > 0
  for (let lag = 1; lag < p.length && best; lag++) {
    let score = 0
    for (let i = 0; i < p.length; i++) score += d[i] * p[(i + lag) % p.length]
    if (score >= zero - 1e-10 * norm) best = false
  }
  if (best !== row.zero_peak || row.lags !== p.length)
    throw Error('Circular shift check disagreed.')
  return { ...after, before, best }
}
