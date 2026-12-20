export interface Phase {
  id: string
  sg: number
  gap: number | null
  direct: number | null
  formation: number | null
  hull: number | null
  shard: number
  ordinal: number
  file?: string
  sha256?: string
}
export interface FamilyCatalog {
  keys: string[]
  offsets: number[]
  columns: {
    [K in Exclude<keyof Phase, 'file' | 'sha256'>]: K extends 'id'
      ? number[]
      : Phase[K][]
  }
  database: string
  links: string
  script: string
}
export interface Bounds {
  gap_min: number
  gap_max: number
  max_hull: number
  direct_margin: number
  space_group?: number | null
}
interface Counts {
  records: number
  represented: number
  compared: number
  positive: number
  crosses: number
  spread: number[]
  withinGroup: number[]
}
interface Bin {
  records: number
  compositions: number
  missingEither: number
  missingGap: number
  missingFormation: number
  maxRecords: number
  windows: Counts[]
}
export interface FamilyStudy {
  all: Bin[]
  linked: Bin[]
  bins: string[]
  windows: number[]
  spreads: number[]
  database: string
  script: string
  links: string
}
export function alternatives(data: FamilyCatalog, key: string): Phase[] {
  const j = data.keys.indexOf(key)
  if (j < 0) return []
  const cols = data.columns,
    rows = []
  for (let i = data.offsets[j]; i < data.offsets[j + 1]; i++) {
    rows.push({
      id: 'agm' + String(cols.id[i]).padStart(9, '0'),
      sg: cols.sg[i],
      gap: cols.gap[i],
      direct: cols.direct[i],
      formation: cols.formation[i],
      hull: cols.hull[i],
      shard: cols.shard[i],
      ordinal: cols.ordinal[i],
    })
  }
  return rows
}
export function fromIndex(
  reply: unknown,
  id: string,
  key: string,
  expected?: Pick<Phase, 'shard' | 'ordinal' | 'sg' | 'gap' | 'sha256'>,
): Phase[] {
  const data = reply as {
    composition: string
    rows: (Phase & { composition: string })[]
  }
  if (
    !data ||
    data.composition !== key ||
    !Array.isArray(data.rows) ||
    !data.rows.some((r) => r.id === id) ||
    data.rows.some((r) => r.composition !== key) ||
    new Set(data.rows.map((r) => r.id)).size !== data.rows.length
  )
    throw Error('Index results do not match this selection.')
  if (expected) {
    const selected = data.rows.find((r) => r.id === id)!
    if (
      selected.sg !== expected.sg ||
      selected.gap !== expected.gap ||
      selected.shard !== expected.shard ||
      selected.ordinal !== expected.ordinal ||
      (expected.sha256 !== undefined && selected.sha256 !== expected.sha256) ||
      data.rows.some(
        (r) =>
          !r.file ||
          !/^[a-f0-9]{64}$/.test(r.sha256 ?? '') ||
          !Number.isSafeInteger(r.ordinal) ||
          r.ordinal < 0 ||
          !Number.isSafeInteger(r.shard) ||
          r.shard < 0,
      )
    )
      throw Error(
        'Source metadata changed. Refresh the screening results before comparing calculations.',
      )
  }
  return data.rows
}
export function comparePhases(rows: Phase[], window: number, filters: Bounds) {
  if (!Number.isFinite(window) || window < 0)
    throw Error('Invalid comparison window.')
  const energies = rows.flatMap((r) =>
    r.formation === null ? [] : [r.formation],
  )
  const ref = energies.length ? Math.min(...energies) : null
  const records = rows.map((r) => {
    const relative =
      ref === null || r.formation === null ? null : (r.formation - ref) * 1000
    const inside = relative !== null && relative <= window + 1e-9
    const match =
      r.gap === null || r.direct === null || r.hull === null
        ? null
        : (filters.space_group == null || r.sg === filters.space_group) &&
          r.gap >= filters.gap_min &&
          r.gap <= filters.gap_max &&
          r.hull >= 0 &&
          r.hull <= filters.max_hull &&
          r.direct >= r.gap &&
          r.direct <= r.gap + filters.direct_margin + 1e-10
    return { ...r, relative, inside, match }
  })
  const pool = records.filter((r) => r.inside)
  const gaps = pool.flatMap((r) => (r.gap === null ? [] : [r.gap]))
  const matches = pool.filter((r) => r.match).length
  const assessed = pool.filter((r) => r.match !== null).length
  const spread = gaps.length < 2 ? null : Math.max(...gaps) - Math.min(...gaps)
  return {
    ref,
    window,
    records,
    considered: pool.length,
    observed: gaps.length,
    matches,
    assessed,
    spread,
  }
}
export function population(
  study: FamilyStudy,
  scope: 'all' | 'linked',
  bin: number,
  spread: number,
) {
  const t = study.spreads.indexOf(spread)
  if (t < 0 || !Number.isInteger(bin) || bin < -1 || bin >= study.bins.length)
    throw Error('Unknown composition group.')
  const groups = bin === -1 ? study[scope] : [study[scope][bin]]
  const sum = (f: (b: Bin) => number) => groups.reduce((s, b) => s + f(b), 0)
  return {
    scope,
    spread,
    elements: bin === -1 ? 'All' : study.bins[bin],
    compositions: sum((b) => b.compositions),
    records: sum((b) => b.records),
    missing: sum((b) => b.missingEither),
    series: study.windows.map((window, i) => {
      const total = (f: (c: Counts) => number) => sum((b) => f(b.windows[i]))
      return {
        window,
        represented: total((c) => c.represented),
        records: total((c) => c.records),
        compared: total((c) => c.compared),
        positive: total((c) => c.positive),
        crosses: total((c) => c.crosses),
        changed: total((c) => c.spread[t]),
        sameGroup: total((c) => c.withinGroup[t]),
      }
    }),
  }
}

// Compute examples from the unscreened linked catalog. Ties retain the
// lexicographic source order. Each composition contributes at most one row.
export function spreadExamples(
  data: FamilyCatalog,
  limit: number,
  threshold: number,
  bin: number,
  sameGroup = false,
) {
  const result: {
    group?: number
    lowId?: string
    highId?: string
    key: string
    low: number
    high: number
    spread: number
    count: number
  }[] = []
  const c = data.columns
  for (const [j, key] of data.keys.entries()) {
    const elements = (key.match(/[A-Z]/g) ?? []).length
    if (bin >= 0 && Math.min(5, elements) !== bin + 1) continue
    const start = data.offsets[j]
    const base = c.formation[start]
    if (base == null) continue
    // Apply a single composition-wide energy cutoff, even when the
    // lowest-energy calculation belongs to a different space group.
    const groups = new Map<number, { lo: number; hi: number; count: number }>()
    for (let i = start; i < data.offsets[j + 1]; i++) {
      const energy = c.formation[i],
        gap = c.gap[i]
      if (energy == null || 1000 * (energy - base) > limit + 1e-9) break
      if (gap == null) continue
      const group = sameGroup ? c.sg[i] : 0
      if (sameGroup && !(Number.isInteger(group) && group >= 1 && group <= 230))
        continue
      const stats = groups.get(group) ?? { lo: i, hi: i, count: 0 }
      if (gap < c.gap[stats.lo]!) stats.lo = i
      if (gap > c.gap[stats.hi]!) stats.hi = i
      stats.count++
      groups.set(group, stats)
    }
    let best: (typeof result)[number] | undefined
    for (const [group, { lo, hi, count }] of groups) {
      const low = c.gap[lo]!,
        high = c.gap[hi]!,
        spread = high - low
      if (count < 2 || spread + 1e-12 < threshold) continue
      // Resolve tied spreads by smaller SG number, then retain the first
      // endpoint in formation-energy and source-ID order.
      if (
        best &&
        (spread < best.spread - 1e-12 ||
          (Math.abs(spread - best.spread) <= 1e-12 && group >= best.group!))
      )
        continue
      best = { key, low, high, spread, count }
      if (sameGroup) {
        best.group = group
        best.lowId = 'agm' + String(c.id[lo]).padStart(9, '0')
        best.highId = 'agm' + String(c.id[hi]).padStart(9, '0')
      }
    }
    if (best) result.push(best)
  }
  return result.sort((a, b) => b.spread - a.spread)
}

// The linked set is part of the full release. Subtract it before comparing
// rates, then weight both cohorts by the same pooled composition counts.
export function compareCohorts(
  study: FamilyStudy,
  energy: number,
  spread: number,
  bin: number,
  positiveOnly: boolean,
  sameGroup: boolean,
) {
  const i = study.windows.indexOf(energy),
    j = study.spreads.indexOf(spread)
  if (
    i < 0 ||
    j < 0 ||
    !Number.isInteger(bin) ||
    bin < -1 ||
    bin >= study.bins.length
  )
    throw Error('Invalid cohort comparison settings')
  const denominator = positiveOnly ? 'positive' : 'compared'
  const outcome = sameGroup ? 'withinGroup' : 'spread'
  const counts = (n: number, changed: number) => {
    if (
      !Number.isSafeInteger(n) ||
      !Number.isSafeInteger(changed) ||
      changed < 0 ||
      changed > n
    )
      throw Error('Inconsistent disjoint composition counts')
    return { n, changed, rate: n ? changed / n : null }
  }
  const groups = study.bins.flatMap((elements, k) => {
    if (bin !== -1 && k !== bin) return []
    const full = study.all[k].windows[i],
      subset = study.linked[k].windows[i]
    const linked = counts(subset[denominator], subset[outcome][j])
    const unlinked = counts(
      full[denominator] - linked.n,
      full[outcome][j] - linked.changed,
    )
    return [
      {
        elements,
        linked,
        unlinked,
        pooled: linked.n && unlinked.n ? linked.n + unlinked.n : 0,
      },
    ]
  })
  const support = groups.reduce((sum, g) => sum + g.pooled, 0)
  const strata = groups.map((g) => ({
    ...g,
    weight: support ? g.pooled / support : null,
  }))
  function summarize(key: 'linked' | 'unlinked') {
    const raw = counts(
      groups.reduce((s, g) => s + g[key].n, 0),
      groups.reduce((s, g) => s + g[key].changed, 0),
    )
    const included = groups.filter((g) => g.pooled > 0)
    const standardized = support
      ? included.reduce((s, g) => s + g.pooled * g[key].rate!, 0) / support
      : null
    return {
      ...raw,
      standardized,
      excluded: raw.n - included.reduce((s, g) => s + g[key].n, 0),
    }
  }
  const linked = summarize('linked'),
    unlinked = summarize('unlinked')
  return {
    energy,
    spread,
    denominator,
    outcome,
    strata,
    support,
    linked,
    unlinked,
    difference:
      linked.standardized === null || unlinked.standardized === null
        ? null
        : linked.standardized - unlinked.standardized,
  }
}
