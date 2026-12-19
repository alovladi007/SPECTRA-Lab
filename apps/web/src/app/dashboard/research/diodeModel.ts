export type Reading = [number, number, number]
export type Trace = { points: Reading[]; invalid: number; sha256?: string }
export interface Junctions {
  credit: string
  source: string
  revision: string
  traces: Record<string, Trace>
}
type Fit = { saturation: number; slope: number; series: number; rms: number }
export function voltage(m: Fit, i: number) {
  return m.slope * Math.log1p(i / m.saturation) + m.series * i
}
export function readJunction(text: string): Trace {
  const lines = text.trim().split(/\r?\n/),
    header = lines.shift()?.trim()
  if (header !== 'v_set,v_meas,i_meas' && header !== 'v_meas,i_meas')
    throw Error('Use v_meas,i_meas or v_set,v_meas,i_meas as the header.')
  if (lines.length > 3000 || lines.length < 12)
    throw Error('Provide 12–3,000 readings.')
  const points: Reading[] = []
  let invalid = 0
  for (const [i, line] of lines.entries()) {
    const cols = line.split(',').map((x) => x.trim())
    if (
      cols.length !== header.split(',').length ||
      cols.some(
        (x) => !/^([+-]?(?:\d+\.?\d*|\.\d+)(?:[Ee][+-]?\d+)?|nan)$/i.test(x),
      )
    )
      throw Error('Invalid field at row ' + (i + 2))
    if (cols.some((x) => /^nan$/i.test(x))) {
      invalid++
      continue
    }
    const nums = cols.map(Number)
    if (nums.some((x) => !Number.isFinite(x) || Math.abs(x) > 1e4))
      throw Error('Check voltage and current units at row ' + (i + 2))
    const [v, iamp] = nums.slice(-2)
    points.push([nums[0], v, iamp])
  }
  if (points.length < 12) throw Error('Too few finite readings.')
  return { points, invalid }
}

// Profile log(Is), solving for both linear coefficients at each ordinate.
// If constrained, both box edges in each direction are explored explicitly.
export function fitDiode(rows: Reading[], withSeries = true): Fit {
  if (rows.length < 6 || rows.some((r) => !(r[1] > 0 && r[2] > 0)))
    throw Error('Select at least six positive readings.')
  function at(z: number) {
    const saturation = Math.exp(z)
    let aa = 0,
      ab = 0,
      bb = 0,
      ay = 0,
      by = 0
    for (const [, v, i] of rows) {
      const a = Math.log1p(i / saturation)
      aa += a * a
      ab += a * i
      bb += i * i
      ay += a * v
      by += i * v
    }
    const det = aa * bb - ab * ab
    const clip = (v: number, max: number, min = 0) =>
      Math.max(min, Math.min(max, v))
    let best = { saturation, slope: 0, series: 0, rms: Infinity }
    function tryPair(slope: number, series: number) {
      if (slope < 0.001 || slope > 1 || series < 0 || series > 1e6) return
      const model = { saturation, slope, series, rms: 0 }
      const rms = Math.sqrt(
        rows.reduce((sum, [, v, i]) => sum + (v - voltage(model, i)) ** 2, 0) /
          rows.length,
      )
      if (rms < best.rms) best = { ...model, rms }
    }
    tryPair(clip(ay / aa, 1, 0.001), 0)
    if (withSeries) {
      if (det > 1e-14 * aa * bb)
        tryPair((ay * bb - by * ab) / det, (by * aa - ay * ab) / det)
      for (const a of [0.001, 1]) tryPair(a, clip((by - a * ab) / bb, 1e6))
      tryPair(clip((ay - 1e6 * ab) / aa, 1, 0.001), 1e6)
    }
    return best
  }
  let best = at(-60)
  for (let z = -59; z <= -1; z++) {
    const v = at(z)
    if (v.rms < best.rms) best = v
  }
  let a = Math.max(-60, Math.log(best.saturation) - 1),
    b = Math.min(-1, Math.log(best.saturation) + 1)
  for (let k = 0; k < 46; k++) {
    const l = a + (b - a) / 3,
      r = b - (b - a) / 3
    if (at(l).rms < at(r).rms) b = r
    else a = l
  }
  return at((a + b) / 2)
}
export function measure(
  rows: Reading[],
  minimum: number,
  maximum: number,
  celsius: number,
) {
  if (!(minimum > 0 && maximum > minimum && celsius >= -80 && celsius <= 200))
    throw Error('Check temperature and current bounds.')
  const selected = rows
    .filter(([, v, i]) => v > 0 && i >= minimum && i <= maximum)
    .sort((a, b) => a[2] - b[2])
  if (
    selected.length < 12 ||
    selected.at(-1)![2] / selected[0][2] < 10 ||
    new Set(selected.map((r) => r[2])).size < 12
  )
    throw Error(
      'Choose at least 12 distinct positive currents spanning a decade.',
    )
  const n = selected.length
  const full = fitDiode(selected)
  const plain = fitDiode(selected, false)
  const blocks = Array.from({ length: 4 }, (_, k) => {
    const lo = Math.floor((n * k) / 4),
      hi = Math.floor((n * (k + 1)) / 4)
    const held = selected.slice(lo, hi),
      train = selected.slice(0, lo).concat(selected.slice(hi))
    function loss(series: boolean) {
      const f = fitDiode(train, series)
      const rms = Math.sqrt(
        held.reduce((sum, [, v, i]) => sum + (v - voltage(f, i)) ** 2, 0) /
          held.length,
      )
      return { rms, fit: f }
    }
    return {
      from: held[0][2],
      to: held[held.length - 1][2],
      n: held.length,
      series: loss(true),
      plain: loss(false),
    }
  })
  const pooled = (key: 'plain' | 'series') =>
    Math.sqrt(blocks.reduce((s, r) => s + r.n * r[key].rms ** 2, 0) / n)
  const ideality = full.slope / (8.617333262e-5 * (273.15 + celsius))
  const edge =
    full.saturation <= Math.exp(-59.99) ||
    full.saturation >= Math.exp(-1.01) ||
    full.slope <= 0.00101 ||
    full.slope >= 0.999 ||
    full.series >= 999999
  return {
    full,
    plain,
    blocks,
    ideal: ideality,
    edge,
    plainCV: pooled('plain'),
    seriesCV: pooled('series'),
    n,
    celsius,
    minimum,
    maximum,
    results: selected.map(([, v, i]) => ({
      amps: i,
      volts: v,
      modeled: voltage(full, i),
      residual: v - voltage(full, i),
    })),
  }
}
export function spice(report: ReturnType<typeof measure>) {
  if (report.edge) throw Error('At fit boundary')
  const { full, ideal, celsius, results } = report
  return [
    '* SPECTRA exploratory forward-only model. Reverse and temperature dependence are unverified.',
    '* Validated range must be determined independently. Fit window ' +
      results[0].amps +
      ' to ' +
      results[results.length - 1].amps +
      ' A.',
    '.model SPECTRA_D D(IS=' +
      full.saturation.toExponential(10) +
      ' N=' +
      ideal.toFixed(10) +
      ' RS=' +
      full.series.toExponential(10) +
      ' TNOM=' +
      celsius +
      ')',
    '',
  ].join('\n')
}
