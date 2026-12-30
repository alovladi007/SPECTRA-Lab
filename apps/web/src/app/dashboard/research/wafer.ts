// Plate coordinates are millimetres. All vector components and coefficients are nanometres.
export interface Mark {
  x: number
  y: number
  dx: number
  dy: number
}
export interface Vector {
  dx: number
  dy: number
}
export type Order = 1 | 2 | 3
export const terms = ['1', 'u', 'v', 'u²', 'uv', 'v²', 'u³', 'u²v', 'uv²', 'v³']
export const width = (order: Order) => ((order + 1) * (order + 2)) / 2
const norm = (t: Vector) => Math.hypot(t.dx, t.dy)
const dot = (a: number[], b: number[]) => a.reduce((s, v, i) => s + v * b[i], 0)
const percentile = (a: number[], p: number) =>
  [...a].sort((x, y) => x - y)[Math.max(0, Math.ceil(p * a.length) - 1)]
function describe(rows: Vector[]) {
  const v = rows.map(norm)
  return {
    rms: Math.sqrt(dot(v, v) / v.length),
    median: percentile(v, 0.5),
    p95: percentile(v, 0.95),
    peak: Math.max(...v),
  }
}
function random(seed: number) {
  let state = seed
  return () => {
    state = (Math.imul(1664525, state) + 1013904223) >>> 0
    return state / 4294967296
  }
}
export function benchmark(seed = 413) {
  const rng = random(seed)
  const noise = () =>
    0.28 * Math.sqrt(-2 * Math.log(1 - rng())) * Math.cos(2 * Math.PI * rng())
  const rows: Mark[] = []
  for (let j = -8; j <= 8; j++)
    for (let i = -8; i <= 8; i++) {
      const x = i * 18,
        y = j * 18,
        u = x / 150,
        v = y / 150,
        r2 = u * u + v * v
      if (r2 > 0.965) continue
      const local = 2.2 * Math.exp(-((u - 0.36) ** 2 + (v + 0.25) ** 2) / 0.04)
      const outlier = rng() < 0.035
      rows.push({
        x,
        y,
        dx:
          1.6 +
          2 * u -
          3.5 * v +
          1.8 * u * v +
          4.5 * u * r2 +
          local +
          noise() +
          (outlier ? 6 : 0),
        dy:
          -0.9 +
          3.1 * u -
          0.6 * v -
          1.3 * u * u +
          4.5 * v * r2 +
          noise() -
          (outlier ? 5 : 0),
      })
    }
  return rows
}
export const header = 'x_mm,y_mm,dx_nm,dy_nm'
export const csv = (rows: Mark[]) =>
  [header, ...rows.map((r) => [r.x, r.y, r.dx, r.dy].join(','))].join('\n') +
  '\n'
export function parseCSV(s: string, radius: number) {
  if (![100, 150].includes(radius)) throw Error('Choose a 200 or 300 mm wafer.')
  if (s.length > 300000) throw Error('File exceeds 300,000 characters.')
  const [head, ...lines] = s.trim().split(/\r?\n/)
  if (head.trim() !== header) throw Error('Expected CSV header ' + header)
  if (lines.length < 24 || lines.length > 1500)
    throw Error('Provide 24–1,500 unique measurement sites.')
  const seen = new Set<string>()
  return lines.map((line, i) => {
    const cells = line.split(',').map((v) => v.trim())
    const [x, y, dx, dy] = cells.map(Number)
    if (
      cells.length !== 4 ||
      cells.some(
        (v) =>
          !/^[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[-+]?\d+)?$/i.test(v) ||
          !Number.isFinite(+v),
      )
    )
      throw Error('Invalid numeric row at line ' + (i + 2))
    if (Math.hypot(x, y) > radius + 1e-6)
      throw Error('Site outside wafer at line ' + (i + 2))
    if (Math.max(Math.abs(dx), Math.abs(dy)) > 1e5)
      throw Error('Check vector units at line ' + (i + 2))
    if (seen.has(x + ',' + y)) throw Error('Repeated site at line ' + (i + 2))
    seen.add(x + ',' + y)
    return { x, y, dx, dy }
  })
}
function basis(r: Mark, radius: number, order: Order) {
  const u = r.x / radius,
    v = r.y / radius
  return [
    1,
    u,
    v,
    u * u,
    u * v,
    v * v,
    u ** 3,
    u * u * v,
    u * v * v,
    v ** 3,
  ].slice(0, width(order))
}
// Reorthogonalized QR on the weighted design matrix, shared by x and y.
class CoverageError extends Error {}
function factor(X: number[][], weights: number[]) {
  const scale = weights.map(Math.sqrt)
  const q: number[][] = []
  const R = X[0].map(() => X[0].map(() => 0))
  for (let j = 0; j < R.length; j++) {
    const v = X.map((r, i) => r[j] * scale[i])
    for (let pass = 0; pass < 2; pass++)
      for (let k = 0; k < j; k++) {
        const a = dot(q[k], v)
        R[k][j] += a
        for (let i = 0; i < v.length; i++) v[i] -= a * q[k][i]
      }
    R[j][j] = Math.sqrt(dot(v, v))
    if (!(R[j][j] > R[0][0] * 1e-7))
      throw new CoverageError(
        'Insufficient spatial coverage. Lower the degree or add sites in other wafer regions.',
      )
    q.push(v.map((t) => t / R[j][j]))
  }
  return { scale, q, R }
}
function solve(X: number[][], obs: Mark[], weights: number[]) {
  const { scale, q, R } = factor(X, weights)
  function back(k: 'dx' | 'dy') {
    const z = obs.map((r, i) => r[k] * scale[i]),
      c = q.map((v) => dot(v, z))
    for (let j = R.length - 1; j >= 0; j--) {
      for (let i = j + 1; i < R.length; i++) c[j] -= R[j][i] * c[i]
      c[j] /= R[j][j]
    }
    return c
  }
  return { x: back('dx'), y: back('dy') }
}
// Equal-weight geometry diagnostic, independent of all observed vectors.
// With independent per-axis fit errors of SD sigma, the prediction SD at
// a reserved mark z is sigma * ||R^(-T) z||. No normal equations needed.
export function planGeometry(
  training: Mark[],
  reserved: Mark[],
  radius: number,
  order: Order,
) {
  if (
    ![1, 2, 3].includes(order) ||
    ![100, 150].includes(radius) ||
    training.length < width(order) + 2 ||
    training.length > 120 ||
    !reserved.length ||
    training.length + reserved.length > 1500
  )
    throw Error('Check the plan size, diameter and polynomial order.')
  const seen = new Set<string>()
  for (const { x, y } of [...training, ...reserved]) {
    const key = x + ',' + y
    if (
      !Number.isFinite(x) ||
      !Number.isFinite(y) ||
      Math.hypot(x, y) > radius + 1e-6 ||
      seen.has(key)
    )
      throw Error('Check training and reserved positions.')
    seen.add(key)
  }
  const X = training.map((r) => basis(r, radius, order))
  const Z = reserved.map((r) => basis(r, radius, order))
  function factors(matrix: number[][]) {
    const { R } = factor(
      matrix,
      matrix.map(() => 1),
    )
    return Z.map((row) => {
      const v = row.slice()
      for (let j = 0; j < v.length; j++) {
        for (let k = 0; k < j; k++) v[j] -= R[k][j] * v[k]
        v[j] /= R[j][j]
      }
      return Math.sqrt(dot(v, v))
    })
  }
  const summary = (values: number[]) => ({
    pooled: Math.sqrt(dot(values, values) / values.length),
    peak: Math.max(...values),
  })
  const full = factors(X)
  const sites = reserved.map(({ x, y }, index) => ({
    index,
    x,
    y,
    factor: full[index],
  }))
  const omissions = training.map(({ x, y }, index) => {
    let after = null
    try {
      after = summary(factors(X.filter((_, j) => j !== index)))
    } catch (e) {
      if (!(e instanceof CoverageError)) throw e
    }
    return { index, x, y, after }
  })
  return {
    version: 1,
    model: 'equal-weight',
    full: summary(full),
    sites,
    omissions,
  }
}

type Coeff = { x: number[]; y: number[] }
function residual(c: Coeff, b: number[], r: Mark) {
  return { dx: r.dx - dot(c.x, b), dy: r.dy - dot(c.y, b) }
}
export function fit(
  rows: Mark[],
  radius: number,
  order: Order,
  robust: boolean,
) {
  if (rows.length < width(order) + 2)
    throw Error('Too few sites to fit this model.')
  const X = rows.map((r) => basis(r, radius, order))
  let w: number[] = rows.map(() => 1)
  for (let it = 0; it < 20 && robust; it++) {
    const c = solve(X, rows, w)
    const e = rows.map((r, i) => norm(residual(c, X[i], r)))
    const cutoff = Math.max(
      1e-7,
      (2.45 * percentile(e, 0.5)) / Math.sqrt(2 * Math.log(2)),
    )
    const next = e.map((v) => (v > cutoff ? cutoff / v : 1))
    const change = Math.max(...next.map((v, i) => Math.abs(v - w[i])))
    w = next
    if (change < 1e-5) break
  }
  const c = solve(X, rows, w)
  return {
    coeff: c,
    weights: w,
    residuals: rows.map((r, i) => residual(c, X[i], r)),
  }
}
// Greedy information gain. The selected positions never depend on the measured vectors.
export type SitePlan = 'information' | 'coverage' | 'alternating'
export function design(
  rows: Mark[],
  radius: number,
  order: Order,
  n: number,
  strategy: SitePlan = 'information',
) {
  if (!Number.isInteger(n) || n < width(order) || n > rows.length)
    throw Error('Invalid selection budget.')
  const X = rows.map((r) => basis(r, radius, order))
  const inv: number[][] = X[0].map((_, i) =>
    X[0].map((_, j) => (i === j ? 1e7 : 0)),
  )
  const scores = X.map((v) => dot(v, v) * 1e7)
  const selected: number[] = []
  const distances = rows.map(() => Infinity)
  for (let k = 0; k < n; k++) {
    // Share a full-rank information design before spending any slots on
    // geometric coverage. Distances never use the measured displacements.
    const extra = k - width(order)
    const spread =
      extra >= 0 &&
      (strategy === 'coverage' ||
        (strategy === 'alternating' && extra % 2 === 0))
    const criterion = spread ? distances : scores
    const j = criterion.indexOf(Math.max(...criterion))
    if (strategy !== 'information') {
      for (let i = 0; i < rows.length; i++)
        distances[i] = Math.min(
          distances[i],
          (rows[i].x - rows[j].x) ** 2 + (rows[i].y - rows[j].y) ** 2,
        )
      distances[j] = -Infinity
    }
    selected.push(j)
    const b = inv.map((r) => dot(r, X[j]))
    const den = 1 + dot(X[j], b)
    if (den <= 0) throw Error('Ill-conditioned design. Check site spacing.')
    for (let u = 0; u < b.length; u++)
      for (let v = 0; v < b.length; v++) inv[u][v] -= (b[u] * b[v]) / den
    for (let i = 0; i < scores.length; i++) scores[i] -= dot(b, X[i]) ** 2 / den
    scores[j] = -Infinity
  }
  return selected
}
function sector(r: Mark) {
  return Math.min(
    5,
    Math.floor(((Math.atan2(r.y || 0, r.x || 0) + Math.PI) * 3) / Math.PI),
  )
}
export function assess(
  rows: Mark[],
  radius: number,
  order: Order,
  robust: boolean,
  n: number,
  strategy: SitePlan = 'information',
) {
  // Preserve the benchmark's row-major tie order, including for imported CSVs.
  // Do all reductions in this order too, then restore the input indices.
  const original = rows
    .map((_, i) => i)
    .sort((i, j) => rows[i].y - rows[j].y || rows[i].x - rows[j].x)
  const ordered = original.map((i) => rows[i])
  const undo = <T>(values: T[]) => {
    const out = new Array<T>(values.length)
    original.forEach((index, j) => {
      out[index] = values[j]
    })
    return out
  }
  const result = assessOrdered(ordered, radius, order, robust, n, strategy)
  return {
    ...result,
    weights: undo(result.weights),
    residuals: undo(result.residuals),
    cv: undo(result.cv),
    predicted: undo(result.predicted),
    selection: result.selection.map((i) => original[i]),
  }
}
function assessOrdered(
  rows: Mark[],
  radius: number,
  order: Order,
  robust: boolean,
  n: number,
  strategy: SitePlan,
) {
  const cv: Vector[] = Array(rows.length)
  const groups = rows.map(sector)
  const full = fit(rows, radius, order, robust)
  const regions = []
  for (let k = 0; k < 6; k++) {
    const train = rows.filter((_, i) => groups[i] !== k)
    if (rows.length - train.length < 2)
      throw Error(
        'Spatial validation needs two or more sites in each of six angular sectors.',
      )
    const { coeff } = fit(train, radius, order, robust)
    const test: Vector[] = []
    rows.forEach((r, i) => {
      if (groups[i] === k) {
        cv[i] = residual(coeff, basis(r, radius, order), r)
        test.push(cv[i])
      }
    })
    regions.push({ sector: k, sites: test.length, ...describe(test) })
  }
  const selection = design(rows, radius, order, n, strategy)
  const chosen = new Set(selection)
  const panel = fit(
    selection.map((i) => rows[i]),
    radius,
    order,
    robust,
  )
  const predicted = rows.map((r) =>
    residual(panel.coeff, basis(r, radius, order), r),
  )
  const withheld = predicted.filter((_, i) => !chosen.has(i))
  if (!withheld.length) throw Error('Reserve sites for validation.')
  return {
    order,
    radius,
    robust,
    budget: n,
    strategy,
    ...full,
    raw: describe(rows),
    fitted: describe(full.residuals),
    blocked: describe(cv),
    planning: describe(withheld),
    regions,
    selection,
    cv,
    predicted,
    sparseCoefficients: panel.coeff,
  }
}
