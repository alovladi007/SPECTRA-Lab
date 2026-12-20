import type { LinkRow, RecordRow, Row } from './Screen'

export type CrystalBounds = {
  gap_min: number
  gap_max: number
  max_hull: number
  space_group: number | null
  direct_margin: number
  element: string | null
}

type Geometry = Record<string, { geometry: string; volume_ratio: number }>
type Entry = RecordRow | LinkRow
type Stage = { key: string; label: string; remaining: number; excluded: number }
export const spread = (r: LinkRow) =>
  Math.max(r.gap, r.opt, r.mbj) - Math.min(r.gap, r.opt, r.mbj)

export function split(r: Row): RecordRow {
  return {
    id: r[0],
    formula: r[1],
    system: r[2],
    sg: r[3],
    gap: r[4],
    direct: r[5],
    hull: r[6],
    formation: r[7],
    shard: r[8],
    ordinal: r[9],
    composition: r[10],
  }
}

// First-failure accounting: a row outside several bounds is only removed once.
// Preserve release order for tied spreads and the sorted portable projection.
export function screenCollection(
  source:
    | { kind: 'pairs'; links: LinkRow[]; geometry: Geometry; grade: string }
    | { kind: 'portable'; records: RecordRow[] },
  filters: CrystalBounds,
  query: string,
) {
  const q = query.trim().toLowerCase()
  let rows: Entry[] = source.kind === 'pairs' ? source.links : source.records
  const total = rows.length
  const stages: Stage[] = []
  function apply(
    key: string,
    label: string,
    include: (row: Entry) => boolean,
    enabled = true,
  ) {
    const before = rows.length
    if (enabled) rows = rows.filter(include)
    stages.push({
      key,
      label,
      remaining: rows.length,
      excluded: before - rows.length,
    })
  }
  if (source.kind === 'pairs') {
    apply(
      'geometry',
      'Geometry',
      (r) => source.geometry[r.id]?.geometry === source.grade,
      source.grade !== 'all',
    )
  }
  apply(
    'query',
    'Formula or ID',
    (r) =>
      r.id.toLowerCase().includes(q) ||
      r.formula.toLowerCase().includes(q) ||
      ('jid' in r && r.jid.toLowerCase().includes(q)),
    !!q,
  )
  apply(
    'element',
    'Element',
    (r) =>
      (r.composition.match(/[A-Z][a-z]?/g) ?? ([] as string[])).includes(
        filters.element!,
      ),
    !!filters.element,
  )
  apply(
    'space_group',
    'Space group',
    (r) => r.sg === filters.space_group,
    filters.space_group !== null,
  )
  const allowed = (v: number) => v >= filters.gap_min && v <= filters.gap_max
  apply(
    'gap',
    source.kind === 'pairs' ? 'All three band gaps' : 'PBE gap',
    (r) =>
      allowed(r.gap) && (!('jid' in r) || (allowed(r.opt) && allowed(r.mbj))),
  )
  apply(
    'hull',
    source.kind === 'pairs' ? 'Both hull energies' : 'Reported hull',
    (r) =>
      r.hull >= 0 &&
      r.hull <= filters.max_hull &&
      (!('jid' in r) || r.reconstructed <= filters.max_hull),
  )
  apply(
    'direct',
    'Direct gap margin',
    (r) =>
      r.direct >= r.gap && r.direct <= r.gap + filters.direct_margin + 1e-10,
  )
  if (source.kind === 'pairs')
    (rows as LinkRow[]).sort((a, b) => spread(a) - spread(b))
  return {
    rows,
    audit: {
      version: 1,
      total,
      stages,
      matches: rows.length,
      compositions: new Set(rows.map((r) => r.composition)).size,
      ordering:
        source.kind === 'pairs'
          ? 'Ascending three-gap spread, then original link order'
          : 'Ascending PBE gap in original projection order',
      directToleranceEV: 1e-10,
    },
  }
}

const ticks = [
  ['gap_min', 50],
  ['gap_max', 50],
  ['direct_margin', 5],
  ['max_hull', 5],
] as const

// Reuse the actual selector on the whole collection, including rows outside
// the current screen. A relaxed bound can admit a previously excluded row.
export function screenSensitivity(
  source: Parameters<typeof screenCollection>[0],
  filters: CrystalBounds,
  query: string,
) {
  const { rows } = screenCollection(source, filters, query)
  const ids = new Set(rows.map((r) => r.id))
  const common = new Set(ids)
  const union = new Map(rows.map((r) => [r.id, r.composition]))
  const changes: {
    field: (typeof ticks)[number][0]
    value: number
    calculations: number
    compositions: number
    gained: number
    lost: number
  }[] = []
  for (const [field, step] of ticks) {
    if (source.kind === 'portable' && field === 'max_hull') continue
    const start = Math.round(filters[field] * 1000)
    if (start % step !== 0 || start / 1000 !== filters[field])
      throw new RangeError('Expected a Studio slider value')
    for (const delta of [-step, step]) {
      const value = (start + delta) / 1000
      const f = { ...filters, [field]: value }
      if (
        f.gap_min < 0 ||
        f.gap_max > 10 ||
        f.gap_min > f.gap_max ||
        f.direct_margin < 0 ||
        f.direct_margin > 1 ||
        f.max_hull < 0 ||
        f.max_hull > 0.3
      )
        continue
      const next = screenCollection(source, f, query)
      const matches = new Set<string>()
      let gained = 0
      for (const r of next.rows) {
        matches.add(r.id)
        union.set(r.id, r.composition)
        if (!ids.has(r.id)) gained++
      }
      for (const key of common) if (!matches.has(key)) common.delete(key)
      changes.push({
        field,
        value,
        gained,
        lost: ids.size + gained - matches.size,
        calculations: next.audit.matches,
        compositions: next.audit.compositions,
      })
    }
  }
  function totals(keys: Set<string>) {
    return {
      calculations: keys.size,
      compositions: new Set(Array.from(keys, (key) => union.get(key))).size,
    }
  }
  return {
    version: 1,
    baseline: totals(ids),
    always: totals(common),
    any: {
      calculations: union.size,
      compositions: new Set(union.values()).size,
    },
    changes,
    commonIds: [...common].sort(),
  }
}
export type Sensitivity = ReturnType<typeof screenSensitivity>
