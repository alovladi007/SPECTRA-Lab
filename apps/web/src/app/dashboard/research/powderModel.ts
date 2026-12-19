// Cu Kα powder comparisons on a uniform 2θ grid. All inputs stay in memory.
export type Reference = [string, number, number[]]
export interface PowderData {
  reference: Reference[]
  samples: Record<string, number[]>
  rows: number
  recomputed: number
  percentiles: number[]
  excluded: Record<string, string>
  wavelength: number
  sha256: string
  doi: string
}
const n = 1701
const norm = (x: number[]) => Math.sqrt(x.reduce((a, b) => a + b * b, 0))
const unit = (x: number[]) => {
  const length = norm(x)
  return length ? x.map((t) => t / length) : x
}
const dot = (x: number[], y: number[]) => x.reduce((a, b, i) => a + b * y[i], 0)
const axis = (i: number) => 5 + i / 20

export function traceCsv(y: number[], span: Window = full) {
  return (
    'two_theta_deg,intensity\n' +
    y
      .slice(span[0], span[1] + 1)
      .map((v, i) => axis(i + span[0]).toFixed(2) + ',' + v.toPrecision(9))
      .join('\n') +
    '\n'
  )
}
export function parseScan(csv: string) {
  if (csv.length > 2000000) throw Error('Choose a CSV under 2 MB.')
  const lines = csv.trim().split(/\r?\n/)
  if (lines[0].trim().replace(/^\uFEFF/, '') !== 'two_theta_deg,intensity')
    throw Error('Expected two_theta_deg,intensity as the first line.')
  const x: number[] = [],
    y: number[] = []
  lines.slice(1).forEach((line, i) => {
    const fields = line.split(',').map((v) => v.trim())
    const [angle, value] = fields.map(Number)
    if (
      fields.length !== 2 ||
      !fields.every((v) =>
        /^[+-]?(?:\d+\.?\d*|\.\d+)(?:[Ee][+-]?\d+)?$/.test(v),
      ) ||
      !Number.isFinite(angle) ||
      angle < 0 ||
      angle > 180 ||
      !(value >= 0 && value <= 1e20) ||
      (i && angle <= x[i - 1])
    )
      throw Error(
        'Check angle order and nonnegative finite intensity at line ' +
          (i + 2) +
          '.',
      )
    x.push(angle)
    y.push(value)
  })
  const lo = Math.max(0, Math.ceil((x[0] - 5) * 20 - 1e-8)),
    hi = Math.min(n - 1, Math.floor((x[x.length - 1] - 5) * 20 + 1e-8))
  if (x.length < 2 || hi - lo < 600)
    throw Error('Include at least 30° of continuous data within 5–90° 2θ.')
  let j = 1
  const sampled = Array.from({ length: n }, (_, i) => {
    if (i < lo || i > hi) return 0
    const angle = axis(i)
    while (j < x.length - 1 && x[j] < angle) j++
    if (x[j] - x[j - 1] > 0.100001)
      throw Error('Sampling gaps may not exceed 0.10°.')
    return (
      y[j - 1] + ((y[j] - y[j - 1]) * (angle - x[j - 1])) / (x[j] - x[j - 1])
    )
  })
  const measured = sampled.slice(lo, hi + 1)
  if (Math.max(...measured) === Math.min(...measured))
    throw Error('Flat scan. No peaks to match.')
  return { raw: sampled, span: [lo, hi] as Window }
}

export function synthetic(
  data: PowderData,
  first: string,
  second: string,
  portion: number,
  shift: number,
  noise: number,
  seed = 338,
) {
  let state = seed
  const draw = () => {
    state = (Math.imul(1664525, state) + 1013904223) >>> 0
    return state / 4294967296
  }
  return Array.from({ length: n }, (_, i) => {
    const j = i - Math.round(shift / 0.05)
    const a = data.samples[first][j] ?? 0,
      b = data.samples[second][j] ?? 0
    return (
      0.01 +
      (0.015 * i) / n +
      ((1 - portion) * a + portion * b) / 10000 +
      noise * draw()
    )
  })
}

// Subtract a local morphological opening. It suppresses smooth background,
// but can also remove broad diffraction features, particularly in amorphous samples.
function baseline(y: number[]) {
  const filter = (v: number[], op: typeof Math.min) =>
    v.map((_, i) => op(...v.slice(Math.max(0, i - 15), i + 16)))
  const background = filter(filter(y, Math.min), Math.max)
  return unit(y.map((v, i) => Math.max(0, v - background[i])))
}
function kernel(width: number) {
  const sigma = width / (2 * Math.sqrt(2 * Math.log(2)) * 0.05)
  const radius = Math.ceil(4 * sigma)
  return Array.from({ length: 2 * radius + 1 }, (_, i) =>
    Math.exp(-0.5 * ((i - radius) / sigma) ** 2),
  )
}
export type Window = readonly [number, number]
const full: Window = [0, n - 1]
export function profile(
  ref: Reference,
  shift: number,
  width: number,
  span: Window = full,
) {
  const g = kernel(width),
    r = (g.length - 1) / 2,
    y = Array(n).fill(0)
  const p = ref[2]
  for (let i = 0; i < p.length; i += 2) {
    const center = p[i] + shift
    for (
      let j = Math.max(-r, span[0] - center);
      j <= Math.min(span[1] - center, r);
      j++
    )
      y[center + j] += p[i + 1] * g[j + r]
  }
  return unit(y)
}
interface Hit {
  index: number
  shift: number
  score: number
}
function candidates(
  data: PowderData,
  y: number[],
  width: number,
  maxShift: number,
  span: Window,
) {
  const g = kernel(width),
    r = (g.length - 1) / 2
  const blur = Array.from({ length: n + 2 * maxShift }, (_, i) => {
    let v = 0
    for (let k = -r; k <= r; k++) v += g[k + r] * (y[i - maxShift + k] ?? 0)
    return v
  })
  // The peak dot product only approximates the normalization. Refit the top
  // profiles on all grid points before reporting any similarities.
  const approximate: Hit[] = []
  for (let i = 0; i < data.reference.length; i++) {
    const p = data.reference[i][2]
    let sum = 0
    for (let j = 1; j < p.length; j += 2) {
      if (p[j - 1] >= span[0] && p[j - 1] <= span[1]) sum += p[j] * p[j]
    }
    if (!sum) continue
    let best = -1,
      shift = 0
    for (let s = -maxShift; s <= maxShift; s++) {
      let score = 0
      for (let j = 0; j < p.length; j += 2)
        score += p[j + 1] * blur[p[j] + s + maxShift]
      if (score > best) {
        best = score
        shift = s
      }
    }
    approximate.push({ index: i, shift, score: best / Math.sqrt(sum) })
  }
  return approximate
    .sort((a, b) => b.score - a.score)
    .slice(0, 24)
    .map((hit) => {
      const { index, shift } = hit
      let best: Hit = { index, score: -1, shift }
      for (
        let j = Math.max(-maxShift, shift - 1);
        j <= Math.min(maxShift, shift + 1);
        j++
      ) {
        const score = dot(profile(data.reference[index], j, width, span), y)
        if (score > best.score)
          best = { index, shift: j, score: Math.min(score, 1) }
      }
      return best
    })
    .sort((a, b) => b.score - a.score)
}

export function solve(
  data: PowderData,
  raw: number[],
  width = 0.1,
  maxShift = 6,
  span: Window = full,
) {
  if (
    !Number.isInteger(span[0]) ||
    !Number.isInteger(span[1]) ||
    span[0] < 0 ||
    span[1] >= n ||
    span[1] - span[0] < 600 ||
    raw.length !== n ||
    raw.some((v) => !Number.isFinite(v) || v < 0) ||
    !Number.isInteger(maxShift) ||
    maxShift < 0 ||
    maxShift > 12 ||
    !(width >= 0.06 && width <= 0.5)
  )
    throw Error('Invalid profile or fit parameters.')
  const y = [
    ...Array(span[0]).fill(0),
    ...baseline(raw.slice(span[0], span[1] + 1)),
    ...Array(n - span[1] - 1).fill(0),
  ] as number[]
  if (norm(y) === 0)
    throw Error('No resolved features after background removal.')
  const hits = candidates(data, y, width, maxShift, span)
  if (!hits.length) throw Error('No overlapping reference peaks.')
  const top = hits[0],
    v = profile(data.reference[top.index], top.shift, width, span)
  const firstFit = v.map((x) => x * top.score)
  const residual = y.map((x, i) => Math.max(0, x - firstFit[i]))
  const other =
    norm(residual) > 1e-7
      ? candidates(data, residual, width, maxShift, span)
      : []
  const pool = Array.from(
    new Set([...hits.slice(0, 8), ...other.slice(0, 8)].map((x) => x.index)),
  )
  let fit = firstFit
  let best = {
    a: top.index,
    b: -1,
    x: top.score,
    z: 0,
    shift: top.shift,
    explained: top.score ** 2,
  }
  // Exact two-column NNLS at each shared offset for the shortlist.
  // The boundary solution is the best single component.
  for (let s = -maxShift; s <= maxShift; s++) {
    const traces = pool.map((i) => profile(data.reference[i], s, width, span))
    const rhs = traces.map((t) => dot(t, y))
    for (let i = 0; i < pool.length; i++)
      for (let j = i + 1; j < pool.length; j++) {
        const c = dot(traces[i], traces[j]),
          det = 1 - c * c
        if (det <= 1e-5) continue
        const x = (rhs[i] - c * rhs[j]) / det,
          z = (rhs[j] - c * rhs[i]) / det
        const explained = Math.min(1, x * rhs[i] + z * rhs[j])
        if (x <= 0 || z <= 0 || explained <= best.explained + 1e-9) continue
        best = { a: pool[i], b: pool[j], x, z, shift: s, explained }
        fit = traces[i].map((k, t) => x * k + z * traces[j][t])
      }
  }
  return { y, hits, best, fit, firstFit, gain: best.explained - top.score ** 2 }
}
