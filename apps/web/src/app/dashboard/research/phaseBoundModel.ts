import type { Triage } from './phaseModel'

const archive =
  '3e1b90a04da800575b3a4fa2a7d58ce625c9d1542fba9386485663cbab17b019'
const model = '6485173b37f5bfabfdf8f323b0c0275778685cc76cf5c458b4e760dbba5e322b'
export const windows = [5, 10, 25, 50]
export const radii = [0, 1, 5, 10, 25]
export const scales = [0, 10, 25, 50]
export const primary = { window: 25, radius: 5, scale: 10 }
export type Settings = typeof primary
export type Evidence = [string, number, 0 | 1]
export type Alternatives = {
  model: string
  inputs: Record<string, string>
  rows: Record<string, Evidence[]>
}
export type Groups = Map<string, Evidence[]>

export function join(data: Triage, source: Alternatives): Groups {
  if (
    source.model !== model ||
    Object.keys(source.rows).length !== 1957 ||
    data.ranking.length !== 1957 ||
    !['agree', 'mixed'].every((k) => source.inputs[k] === data.inputs[k])
  )
    throw Error('Unexpected model or cohort')
  const groups: Groups = new Map(),
    seen = new Set<string>()
  for (const r of data.ranking) {
    const rows = source.rows[r.key]
    const witness = rows?.find((x) => x[2] === 0) ?? rows?.[0]
    if (
      !rows ||
      groups.has(r.key) ||
      rows.length !== r.n - 1 ||
      1 + rows.filter((x) => x[2] === 1).length !== r.hits ||
      witness?.[0] !== r.witness[0] ||
      witness[1] !== r.witness[2]
    )
      throw Error('Inconsistent witness')
    const anchor: Evidence = [r.id, r.anchor[0], 1]
    const family = [anchor, ...rows]
    family.forEach(([id, e, hit], i) => {
      const d = (e - anchor[1]) * 1000
      if (
        !/^agm[0-9]{9}$/.test(id) ||
        seen.has(id) ||
        ![0, 1].includes(hit) ||
        !Number.isFinite(e) ||
        (i > 0 && (d <= 0 || d > 50 + 1e-9 || e < family[i - 1][1]))
      )
        throw Error('Invalid alternative')
      seen.add(id)
    })
    groups.set(r.key, family)
  }
  if (seen.size !== 5504) throw Error('Missing observations')
  return groups
}

export function contribution(
  row: Evidence,
  anchor: number,
  settings: Settings,
  side: number,
) {
  const nominal = (row[1] - anchor) * 1000
  // Positive side moves a failure toward the anchor and a pass away from it.
  const d =
    nominal === 0
      ? 0
      : Math.max(0, nominal + (row[2] ? 1 : -1) * side * settings.radius)
  return {
    distance: d,
    weight:
      d > settings.window + 1e-9
        ? 0
        : settings.scale
          ? Math.exp(-d / settings.scale)
          : 1,
  }
}
export function shares(rows: Evidence[], settings: Settings) {
  return [-1, 0, 1].map((side) => {
    let pass = 0,
      fail = 0
    for (const r of rows) {
      const { weight } = contribution(r, rows[0][1], settings, side)
      if (r[2]) pass += weight
      else fail += weight
    }
    return fail / (pass + fail)
  })
}

export function study(groups: Groups, settings: Settings) {
  const { window, radius, scale } = settings
  if (
    !windows.includes(window) ||
    !radii.includes(radius) ||
    !scales.includes(scale) ||
    window + radius > 50 ||
    !groups.size
  )
    throw Error('Unsupported scenario')
  const rows = [...groups.keys()]
    .sort()
    .map((key) => ({ key, shares: shares(groups.get(key)!, settings) }))
  const means = [0, 0, 0],
    conflicts = [0, 0, 0],
    atQuarter = [0, 0, 0]
  for (const row of rows) {
    row.shares.forEach((v, i) => {
      means[i] += v / rows.length
      if (v > 0) conflicts[i]++
      if (v >= 0.25) atQuarter[i]++
    })
  }
  return { n: rows.length, means, conflicts, atQuarter, rows }
}

export function packet(
  data: Triage,
  credit: string,
  groups: Groups,
  settings: Settings,
  selected: string,
) {
  if (!groups.has(selected)) throw Error('Unknown composition')
  return {
    schema: 'spectra.phase-bounds.v1',
    settings,
    selected,
    evidence: groups.get(selected),
    result: study(groups, settings),
    model,
    archive,
    inputs: data.inputs,
    credit,
    protocol: 'research/phase_bounds.md',
    units:
      'Window, radius and scale in meV/atom. Scale 0 means equal weights. Evidence gives ID, formation in eV/atom and pass flag. Triples give minimum, nominal and maximum.',
  }
}
