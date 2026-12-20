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
