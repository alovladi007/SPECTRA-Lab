import type { Mark, Order, SitePlan } from './wafer'

export const plans: SitePlan[] = ['information', 'coverage', 'alternating']
export const scenarios = [
  'Smooth field',
  'Local excursion',
  'Edge noise',
  'Mark errors',
]
export const budgets = [14, 20, 28, 36, 48, 60, 80, 100, 120]
export const radius = 150
export const firstSeed = 701391
export type Summary = {
  scenario: number
  budget: number
  order: Order
  robust: boolean
  plan: SitePlan
  rms: number
  p95: number
  peak95: number
  beat: number
  ties: number
  delta: number
  mcSE: number
  worstSeed: number
  worst: number
}
export type WaferStudy = {
  n: number
  sites: number
  audit: number
  firstSeed: number
  rows: Summary[]
  engine: string
  generator: string
  analysis: string
}

function grid(offset: number) {
  const sites = []
  for (let j = -8; j <= 8; j++)
    for (let i = -8; i <= 8; i++) {
      const x = (i + offset) * 18,
        y = (j + offset) * 18,
        u = x / radius,
        v = y / radius,
        r2 = u * u + v * v
      if (r2 <= 0.965) sites.push({ x, y, u, v, r2 })
    }
  return sites
}
const marks = grid(0),
  audit = grid(0.5)

// A separate deterministic stream for each replicate. The same seed reuses
// location, direction and noise draws across all four counterfactuals.
export function trial(seed: number, scenario: number) {
  if (
    !Number.isInteger(seed) ||
    !Number.isInteger(scenario) ||
    scenario < 0 ||
    scenario >= scenarios.length
  )
    throw new Error('Unknown simulated wafer')
  let state = seed >>> 0
  function uniform() {
    state = (state + 0x6d2b79f5) >>> 0
    let a = Math.imul(state ^ (state >>> 15), 1 | state)
    a ^= a + Math.imul(a ^ (a >>> 7), 61 | a)
    return ((a ^ (a >>> 14)) >>> 0) / 4294967296
  }
  const normal = () =>
    Math.sqrt(-2 * Math.log(1 - uniform())) * Math.cos(2 * Math.PI * uniform())
  const angle = 2 * Math.PI * uniform(),
    r = 0.85 * Math.sqrt(uniform())
  const cx = r * Math.cos(angle),
    cy = r * Math.sin(angle),
    direction = 2 * Math.PI * uniform()
  const dx = Math.cos(direction),
    dy = Math.sin(direction)
  const magnitude = 2 + 2 * uniform(),
    radial = 4.5 + 0.65 * normal()
  const shiftX = normal(),
    shiftY = normal(),
    rotation = 3 + 0.5 * normal()
  function field({ x, y, u, v, r2 }: (typeof marks)[number]) {
    const excursion =
      scenario === 1
        ? magnitude * Math.exp(-((u - cx) ** 2 + (v - cy) ** 2) / 0.04)
        : 0
    return {
      x,
      y,
      dx:
        shiftX +
        2 * u -
        rotation * v +
        1.8 * u * v +
        radial * u * r2 +
        dx * excursion,
      dy:
        shiftY +
        rotation * u -
        0.6 * v -
        1.3 * u * u +
        radial * v * r2 +
        dy * excursion,
    }
  }
  const rows = marks.map((site) => {
    const value = field(site)
    const outlier = uniform() < 0.035 && scenario === 3
    const noise = 0.28 * (scenario === 2 ? 1 + 3 * site.r2 ** 2 : 1)
    value.dx += noise * normal() + (outlier ? 6 : 0)
    value.dy += noise * normal() - (outlier ? 5 : 0)
    return value
  })
  return { rows, audit: audit.map(field) }
}

type Coeff = { x: number[]; y: number[] }
const auditBasis = audit.map(({ u, v }) => [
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
])
export function auditError(truth: Mark[], coeff: Coeff) {
  if (truth.length !== audit.length || coeff.x.length !== coeff.y.length)
    throw new Error('Changed audit shape')
  let sum = 0,
    peak = 0
  for (let i = 0; i < truth.length; i++) {
    const row = truth[i],
      v = auditBasis[i]
    let x = 0,
      y = 0
    for (let j = 0; j < coeff.x.length; j++) {
      x += coeff.x[j] * v[j]
      y += coeff.y[j] * v[j]
    }
    const square = (x - row.dx) ** 2 + (y - row.dy) ** 2
    sum += square
    peak = Math.max(square, peak)
  }
  return { rms: Math.sqrt(sum / truth.length), peak: Math.sqrt(peak) }
}
