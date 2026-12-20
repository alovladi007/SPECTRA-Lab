import type { Mark, Order, SitePlan } from './wafer'

type Engine = Pick<typeof import('./wafer'), 'design' | 'fit'>
type Site = { index: number; sector: number }

// Coordinates define both the split and the design tie order. Neither depends
// on vectors or on the order in which rows happened to arrive from an instrument.
export function reserveSites(rows: Mark[], seed: number) {
  if (!Number.isInteger(seed) || seed < 0 || seed > 0xffffffff)
    throw Error('Invalid split seed.')
  const sectors: Site[][] = Array.from({ length: 6 }, () => [])
  const ordered = rows
    .map((_, i) => i)
    .sort((a, b) => rows[a].x - rows[b].x || rows[a].y - rows[b].y)
  for (const [j, index] of ordered.entries()) {
    const { x, y } = rows[index]
    if (!Number.isFinite(x) || !Number.isFinite(y))
      throw Error('Invalid coordinates.')
    if (j && rows[ordered[j - 1]].x === x && rows[ordered[j - 1]].y === y)
      throw Error('Each mark must have a unique location.')
    const sector = Math.min(
      5,
      Math.floor(((Math.atan2(y || 0, x || 0) + Math.PI) * 3) / Math.PI),
    )
    sectors[sector].push({ index, sector })
  }
  let state = seed
  const audit: Site[] = []
  for (const sites of sectors) {
    if (sites.length < 2)
      throw Error('Reserve at least two measured marks in each 60° sector.')
    for (let i = sites.length - 1; i > 0; i--) {
      state = (Math.imul(1664525, state) + 1013904223) >>> 0
      const j = Math.floor((state / 4294967296) * (i + 1))
      const swap = sites[i]
      sites[i] = sites[j]
      sites[j] = swap
    }
    audit.push(...sites.slice(0, Math.max(1, Math.round(sites.length / 5))))
  }
  const reserved = new Set(audit.map((s) => s.index))
  return { audit, candidates: ordered.filter((i) => !reserved.has(i)) }
}

function summary(residuals: { dx: number; dy: number }[]) {
  const errors = residuals
    .map((r) => Math.hypot(r.dx, r.dy))
    .sort((a, b) => a - b)
  const n = errors.length
  return {
    n,
    rms: Math.sqrt(errors.reduce((sum, x) => sum + x * x, 0) / n),
    p95: errors[Math.ceil(0.95 * n) - 1],
    peak: errors[n - 1],
    biasX: residuals.reduce((sum, r) => sum + r.dx, 0) / n,
    biasY: residuals.reduce((sum, r) => sum + r.dy, 0) / n,
  }
}

export function fixedAudit(
  rows: Mark[],
  radius: number,
  order: Order,
  robust: boolean,
  seed: number,
  plans: SitePlan[],
  budgets: number[],
  engine: Engine,
) {
  if (
    ![100, 150].includes(radius) ||
    ![1, 2, 3].includes(order) ||
    rows.length < 24 ||
    rows.length > 1500 ||
    rows.some(
      (r) =>
        !Number.isFinite(r.dx) ||
        !Number.isFinite(r.dy) ||
        Math.hypot(r.x, r.y) > radius + 1e-6,
    )
  )
    throw Error('Invalid wafer measurements.')
  const { audit, candidates } = reserveSites(rows, seed)
  const pool = candidates.map((i) => rows[i])
  const sizes = budgets.filter((n) => n <= pool.length)
  if (
    !plans.length ||
    new Set(plans).size !== plans.length ||
    !sizes.length ||
    budgets.some(
      (n, i) =>
        !Number.isInteger(n) || n < 14 || (i > 0 && n <= budgets[i - 1]),
    )
  )
    throw Error('Invalid plan or budget grid.')
  const results = plans.flatMap((strategy) => {
    const sequence = engine.design(
      pool,
      radius,
      order,
      sizes[sizes.length - 1],
      strategy,
    )
    return sizes.map((budget) => {
      const selection = sequence.slice(0, budget).map((i) => candidates[i])
      const { coeff } = engine.fit(
        selection.map((i) => rows[i]),
        radius,
        order,
        robust,
      )
      const residuals = audit.map(({ index, sector }) => {
        const r = rows[index],
          u = r.x / radius,
          v = r.y / radius
        const terms = [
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
        ]
        const value = (c: number[]) =>
          c.reduce((sum, x, j) => sum + x * terms[j], 0)
        const dx = r.dx - value(coeff.x),
          dy = r.dy - value(coeff.y)
        if (!Number.isFinite(dx) || !Number.isFinite(dy))
          throw Error('Non-finite audit residual.')
        return { index, sector, dx, dy }
      })
      return {
        strategy,
        budget,
        selection,
        coeff,
        residuals,
        ...summary(residuals),
        sectors: Array.from({ length: 6 }, (_, sector) => ({
          sector,
          ...summary(residuals.filter((r) => r.sector === sector)),
        })),
      }
    })
  })
  return { seed, radius, order, robust, audit, candidates, sizes, results }
}
