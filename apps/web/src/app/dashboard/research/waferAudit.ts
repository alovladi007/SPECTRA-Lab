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

function evaluateAudit(
  rows: Mark[],
  radius: number,
  audit: Site[],
  coeff: { x: number[]; y: number[] },
) {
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
    residuals,
    ...summary(residuals),
    sectors: Array.from({ length: 6 }, (_, sector) => ({
      sector,
      ...summary(residuals.filter((r) => r.sector === sector)),
    })),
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
      return {
        strategy,
        budget,
        selection,
        coeff,
        ...evaluateAudit(rows, radius, audit, coeff),
      }
    })
  })
  return { seed, radius, order, robust, audit, candidates, sizes, results }
}

// Only the reference measurements can determine the protocol. Each later
// wafer is aligned by exact physical coordinates before any fit is attempted.
export function lockAudit(
  rows: Mark[],
  audit: ReturnType<typeof fixedAudit>,
  strategy: SitePlan,
  budget: number,
  limit: number,
) {
  if (!Number.isFinite(limit) || limit <= 0)
    throw Error('Enter a positive RMS limit in nm.')
  const chosen = audit.results.find(
    (r) => r.strategy === strategy && r.budget === budget,
  )
  if (!chosen) throw Error('Choose a feasible audit budget and plan.')
  const training = chosen.selection.map((index) => ({ ...rows[index] }))
  const reserved = audit.audit.map(({ index, sector }) => ({
    ...rows[index],
    sector,
  }))
  return {
    version: 1,
    radius: audit.radius,
    order: audit.order,
    robust: audit.robust,
    seed: audit.seed,
    strategy,
    budget,
    limit,
    training,
    reserved,
    frozen: { x: [...chosen.coeff.x], y: [...chosen.coeff.y] },
  }
}

type Protocol = ReturnType<typeof lockAudit>
const position = (r: Mark) => r.x + ',' + r.y
const sameVectors = (a: Mark[], b: Mark[]) =>
  a.length === b.length &&
  a.every((r, i) => r.dx === b[i].dx && r.dy === b[i].dy)

export function confirmWafers(
  protocol: Protocol,
  wafers: Mark[][],
  engine: Pick<Engine, 'fit'>,
) {
  if (!wafers.length || wafers.length > 32)
    throw Error('Choose between 1 and 32 later wafers.')
  const { radius, order, robust, training, reserved, frozen, limit } = protocol
  const required = [...training, ...reserved]
  const audit = reserved.map(({ sector }, index) => ({
    index: index + training.length,
    sector,
  }))
  const aligned: Mark[][] = [required]
  const results = wafers.map((wafer, i) => {
    const fail = (message: string): never => {
      throw Error('Wafer ' + (i + 1) + ' · ' + message)
    }
    if (
      wafer.length > 1500 ||
      wafer.some(
        (r) =>
          ![r.x, r.y, r.dx, r.dy].every(Number.isFinite) ||
          Math.hypot(r.x, r.y) > radius + 1e-6 ||
          Math.max(Math.abs(r.dx), Math.abs(r.dy)) > 1e5,
      )
    )
      fail('Check coordinates, diameter and vector units.')
    const lookup = new Map(wafer.map((r) => [position(r), r]))
    if (lookup.size !== wafer.length) fail('Repeated measurement position.')
    const rows = required.map((r) => {
      const match = lookup.get(position(r))
      if (!match)
        return fail('Missing required position (' + r.x + ', ' + r.y + ') mm.')
      return { ...match }
    })
    const duplicate = aligned.findIndex((previous) =>
      sameVectors(previous, rows),
    )
    if (duplicate !== -1)
      fail(
        'Identical measurements at all required sites to ' +
          (duplicate ? 'wafer ' + duplicate : 'the reference wafer') +
          '.',
      )
    aligned.push(rows)
    const { coeff } = engine.fit(
      rows.slice(0, training.length),
      radius,
      order,
      robust,
    )
    const transfer = evaluateAudit(rows, radius, audit, frozen)
    const refit = evaluateAudit(rows, radius, audit, coeff)
    return {
      wafer: i + 1,
      rows,
      ignored: wafer.length - rows.length,
      coeff,
      transfer,
      refit,
      change: refit.rms - transfer.rms,
      meets: refit.rms <= limit,
    }
  })
  const worst = results.reduce((a, b) => (a.refit.rms >= b.refit.rms ? a : b))
  return {
    protocol,
    results,
    withinLimit: results.filter((r) => r.meets).length,
    worstWafer: worst.wafer,
    meanChange: results.reduce((sum, r) => sum + r.change, 0) / results.length,
  }
}

// The five Studio splits reuse the same measurement vectors. Count actual
// site intersections and retain each design separately for reproduction.
export const auditSeeds = [413, 701391, 2026, 317, 8197]
export type AuditMetric = 'rms' | 'p95' | 'peak'

export function compareSplits(
  rows: Mark[],
  radius: number,
  order: Order,
  robust: boolean,
  budget: number,
  plans: SitePlan[],
  engine: Engine,
) {
  const splits = auditSeeds.map((seed) =>
    fixedAudit(rows, radius, order, robust, seed, plans, [budget], engine),
  )
  const sets = splits.map((s) => new Set(s.audit.map((r) => r.index)))
  const unique = new Set(sets.flatMap((s) => [...s])).size
  const overlap = sets.map((s) =>
    sets.map((t) => [...s].filter((i) => t.has(i)).length),
  )
  return { splits, unique, overlap, budget }
}

export function summarizeSplits(
  comparison: ReturnType<typeof compareSplits>,
  metric: AuditMetric,
) {
  const { splits, overlap } = comparison
  const intersections = overlap.flatMap((row, i) => row.slice(0, i))
  const best = splits.map((s) => Math.min(...s.results.map((r) => r[metric])))
  const summary = splits[0].results.map(({ strategy }, i) => {
    const errors = splits.map((s) => s.results[i][metric])
    return {
      strategy,
      errors,
      mean: errors.reduce((sum, n) => sum + n, 0) / errors.length,
      min: Math.min(...errors),
      max: Math.max(...errors),
      wins: errors.filter((n, j) => n === best[j]).length,
    }
  })
  return {
    metric,
    summary,
    leastShared: Math.min(...intersections),
    mostShared: Math.max(...intersections),
  }
}

export type LockedPlan = ReturnType<typeof lockAudit>

export function serializePlan(
  reference: string,
  rows: Mark[],
  protocol: LockedPlan,
) {
  return (
    JSON.stringify({
      format: 'SPECTRA-wafer-plan-v1',
      reference,
      units: {
        positions: 'mm',
        radius: 'mm',
        vectors: 'nm',
        coefficients: 'nm',
        limit: 'nm',
      },
      rows,
      protocol,
    }) + '\n'
  )
}

// Rebuild the design from the complete reference. No data supplied in a file
// becomes active until site roles, order and the fitted model all agree.
export function restorePlan(
  text: string,
  plans: SitePlan[],
  budgets: number[],
  engine: Engine &
    Pick<typeof import('./wafer'), 'csv' | 'parseCSV' | 'benchmark'>,
) {
  if (text.length > 750000) throw Error('Plan exceeds 750 kB.')
  const saved = JSON.parse(text)
  if (
    saved?.format !== 'SPECTRA-wafer-plan-v1' ||
    !['Simulation · seed 413', 'Imported CSV'].includes(saved.reference) ||
    !Array.isArray(saved.rows) ||
    saved.rows.length < 24 ||
    saved.rows.length > 1500 ||
    !saved.rows.every(
      (r: Mark) => r && [r.x, r.y, r.dx, r.dy].every(Number.isFinite),
    )
  )
    throw Error('Invalid plan or reference measurements.')
  const p = saved.protocol as LockedPlan
  if (
    !p ||
    p.version !== 1 ||
    !auditSeeds.includes(p.seed) ||
    !plans.includes(p.strategy) ||
    !budgets.includes(p.budget) ||
    typeof p.robust !== 'boolean' ||
    ![1, 2, 3].includes(p.order)
  )
    throw Error('Unknown plan settings.')
  const rows = engine.parseCSV(engine.csv(saved.rows), p.radius)
  if (
    saved.reference === 'Simulation · seed 413' &&
    (p.radius !== 150 || engine.csv(rows) !== engine.csv(engine.benchmark()))
  )
    throw Error('Reference differs from the simulation.')
  const report = fixedAudit(
    rows,
    p.radius,
    p.order,
    p.robust,
    p.seed,
    plans,
    budgets,
    engine,
  )
  const protocol = lockAudit(rows, report, p.strategy, p.budget, p.limit)
  // Studio files are deliberately byte-stable. Reject extra, reformatted or
  // repeated fields, including a second interpretation of the same settings.
  if (serializePlan(saved.reference, rows, protocol) !== text)
    throw Error(
      'Plan differs from the reconstructed reference. Use the original export.',
    )
  return { reference: saved.reference as string, rows, protocol }
}
