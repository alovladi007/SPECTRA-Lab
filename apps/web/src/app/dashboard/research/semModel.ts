export interface SemFrame {
  url: string
  dose: number
  sha256: string
  bmp: string
  bar: number[]
  vertical: boolean
}
export interface SemAtlas {
  images: SemFrame[]
  curve: [number, number][]
  doi: string
  table: string
  table_sha256: string
}
export type Scan = { image: number[][]; width: number; height: number }
const avg = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length
const rms = (x: number[]) => Math.sqrt(avg(x.map((y) => y * y)))
function quantile(x: number[], q: number) {
  const a = x.slice().sort((a, b) => a - b)
  const v = q * (a.length - 1),
    i = Math.floor(v)
  return a[i] + (v - i) * ((a[i + 1] ?? a[i]) - a[i])
}
function spread(x: number[]) {
  const mu = avg(x)
  return rms(x.map((v) => v - mu))
}
export function original(file: SemFrame): Scan {
  const b = Uint8Array.from(atob(file.bmp), (c) => c.charCodeAt(0))
  if (b.length !== 308278 || b[0] !== 66 || b[1] !== 77)
    throw Error('Unexpected SEM bitmap')
  const image = Array.from({ length: 480 }, (_, i) =>
    Array.from(b.subarray(1078 + (479 - i) * 640, 1078 + (480 - i) * 640)),
  )
  return { width: 640, height: 480, image }
}
function transpose(a: number[][]) {
  return a[0].map((_, i) => a.map((row) => row[i]))
}
function crossings(a: number[], t: number) {
  const e: number[][] = [[], []]
  for (let i = 0; i < a.length - 1; i++) {
    if (a[i] > t !== a[i + 1] > t) {
      const x = i + (t - a[i]) / (a[i + 1] - a[i])
      e[a[i] < a[i + 1] ? 0 : 1].push(x)
    }
  }
  return e
}
function checkThreshold(threshold: number) {
  if (!Number.isFinite(threshold) || threshold < 0.2 || threshold > 0.8)
    throw Error('Choose an intensity threshold from 20% to 80%.')
}

export function measure(
  scan: Scan,
  threshold = 0.5,
  footer = 60,
  margin = 10,
  bright = true,
) {
  checkThreshold(threshold)
  if (
    !Number.isInteger(margin) ||
    margin < 0 ||
    !Number.isInteger(footer) ||
    footer < 0
  )
    throw Error('Use nonnegative whole pixels for the margins.')
  if (
    !Number.isInteger(scan.height) ||
    !Number.isInteger(scan.width) ||
    scan.height !== scan.image.length ||
    scan.image.some((row) => row.length !== scan.width)
  )
    throw Error('Image dimensions do not match the pixel array.')
  if (scan.height - footer - margin < 60 || scan.width - 2 * margin < 60)
    throw Error('Choose a larger field.')
  const a = scan.image.slice(margin, scan.height - footer).map((r) =>
    r.slice(margin, scan.width - margin).map((v) => {
      if (!Number.isFinite(v) || v < 0 || v > 255)
        throw Error('Use grayscale intensities from 0 to 255.')
      return bright ? v : 255 - v
    }),
  )
  const b = transpose(a)
  const vertical = spread(b.map(avg)) > spread(a.map(avg))
  const field = vertical ? a : b,
    profile = (vertical ? b : a).map(avg)
  const { level, lines, pitch, widths, low, high } = profileEdges(
    profile,
    threshold,
  )
  return {
    vertical,
    profile,
    field,
    level,
    lines,
    pitch,
    width: avg(widths),
    widths,
    low,
    high,
    margin,
    threshold,
  }
}

// A threshold sweep uses the same orientation and spatial average at every
// step. Reuse this profile instead of decoding and transposing the image again.
export function profileEdges(profile: number[], threshold: number) {
  checkThreshold(threshold)
  const low = quantile(profile, 0.05),
    high = quantile(profile, 0.95)
  if (high - low < 8)
    throw Error(
      'Insufficient grating contrast. Check line orientation and crop.',
    )
  const level = low + threshold * (high - low)
  const [up, down] = crossings(profile, level)
  if (profile[0] > level) down.shift()
  const lines = up.slice(0, down.length).map((l, i) => [l, down[i]])
  if (lines.length < 3 || lines.length > 100)
    throw Error('Need 3–100 complete lines.')
  const mids = lines.map(([l, r]) => (l + r) / 2)
  const periods = mids.slice(1).map((x, i) => x - mids[i])
  const pitch = quantile(periods, 0.5)
  const widths = lines.map(([l, r]) => r - l)
  if (
    pitch < 6 ||
    widths.some((w) => w < 2 || w > pitch * 0.95) ||
    periods.some((v) => Math.abs(v - pitch) > pitch * 0.25)
  )
    throw Error('Irregular pattern. Try a different threshold or crop.')
  return { level, lines, pitch, widths, low, high }
}

function detrend(t: number[], x: number[]) {
  const u = avg(t),
    v = avg(x)
  const slope =
    t.reduce((s, p, i) => s + (p - u) * (x[i] - v), 0) /
    t.reduce((s, p) => s + (p - u) ** 2, 0)
  return x.map((z, i) => z - v - slope * (t[i] - u))
}
export function roughness(
  meas: ReturnType<typeof measure>,
  block = 4,
  reps = 499,
) {
  const { field, lines, level, pitch } = meas
  if (!Number.isInteger(block) || block < 1 || block > 16)
    throw Error('Choose a 1–16 pixel block.')
  const tracked: number[][][] = [],
    position: number[] = []
  const raw: number[][][] = []
  for (let i = 0; i + block <= field.length; i += block) {
    const slice = field.slice(i, i + block)
    const profile = slice[0].map(
      (_, j) => slice.reduce((a, row) => a + row[j], 0) / block,
    )
    const all = crossings(profile, level)
    const row = lines.map((pair) =>
      pair.map((x, k) => {
        let pick = NaN,
          dist = pitch * 0.2
        for (const candidate of all[k]) {
          const d = Math.abs(candidate - x)
          if (d < dist) {
            dist = d
            pick = candidate
          }
        }
        return pick
      }),
    )
    raw.push(row)
    if (
      row.every(([l, r]) => Number.isFinite(l) && Number.isFinite(r) && r > l)
    ) {
      position.push(i + (block - 1) / 2)
      tracked.push(row)
    }
  }
  if (tracked.length < 12 || tracked.length < raw.length * 0.8) return null
  const left = lines.map((_, j) =>
    detrend(
      position,
      tracked.map((r) => r[j][0]),
    ),
  )
  const right = lines.map((_, j) =>
    detrend(
      position,
      tracked.map((r) => r[j][1]),
    ),
  )
  const center = left.map((line, j) =>
    line.map((v, i) => (v + right[j][i]) / 2),
  )
  const widths = left.map((line, j) => line.map((v, i) => right[j][i] - v))
  const common = transpose(center).map(avg)
  // Compare observed shared displacement with the same line traces shifted
  // independently along their complete scan windows. No time labels are assumed.
  let state = 14791
  const rand = () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0
    return state / 4294967296
  }
  const n = position.length
  const observed = rms(common)
  const nullRms = []
  if (n === raw.length) {
    for (let k = 0; k < reps; k++) {
      const pooled = Array(n).fill(0)
      for (const sequence of center) {
        const offset = Math.floor(rand() * n)
        for (let i = 0; i < n; i++)
          pooled[i] += sequence[(i + offset) % n] / center.length
      }
      nullRms.push(rms(pooled))
    }
  }
  const variance = rms(center.flat()) ** 2
  const corrected = left
    .concat(right)
    .flatMap((v) => v.map((x, i) => x - common[i]))
  return {
    block,
    tracked,
    position,
    total: raw.length,
    common,
    center,
    rawEdge3s: 3 * rms(left.concat(right).flat()),
    width3s: 3 * rms(widths.flat()),
    removed3s: 3 * rms(corrected),
    commonRms: observed,
    pooledFraction: variance > 0 ? observed ** 2 / variance : 0,
    null95: nullRms.length ? quantile(nullRms, 0.95) : null,
    upperTail: nullRms.length
      ? (1 + nullRms.filter((x) => x >= observed).length) / (reps + 1)
      : null,
  }
}

// Estimate one shared parabolic component after removing each individual
// trace's line. A withheld line never contributes to its own correction.
export function curvature(s: NonNullable<ReturnType<typeof roughness>>) {
  const { position, center, common } = s
  const n = position.length
  const q = detrend(
    position,
    position.map(
      (v) =>
        (((v - position[0]) * 2) / (position[n - 1] - position[0]) - 1) ** 2,
    ),
  )
  const den = q.reduce((a, t) => a + t * t, 0)
  const beta = (x: number[]) => x.reduce((a, v, i) => a + v * q[i], 0) / den
  const coefficients = center.map(beta)
  const pooled = avg(coefficients)
  const fit = q.map((x) => x * pooled)
  const corrected = center.map((r, k) => {
    const held = avg(coefficients.filter((_, j) => j !== k))
    return r.map((v, i) => v - held * q[i])
  })
  const v = rms(center.flat()) ** 2
  return {
    fit,
    pooled,
    coefficients,
    fraction: rms(common) > 0 ? rms(fit) ** 2 / rms(common) ** 2 : 0,
    withheld: v > 0 ? 1 - rms(corrected.flat()) ** 2 / v : 0,
    corrected,
  }
}

export function trimmed(m: ReturnType<typeof measure>, pixels: number) {
  if (
    !Number.isInteger(pixels) ||
    pixels < 0 ||
    pixels * 2 >= m.field.length - 12
  )
    throw Error('Crop exceeds field.')
  return { ...m, field: m.field.slice(pixels, m.field.length - pixels) }
}
