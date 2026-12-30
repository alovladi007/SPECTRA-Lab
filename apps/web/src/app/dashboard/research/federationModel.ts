import type { StructureRecord } from './structureModel'

type Vec = [number, number, number]
type Row = {
  id: string
  lookupId: string
  formula: string
  sites: number
  cell?: StructureRecord
  reason?: string
  formation: number | null
  gap: number | null
}
export type Exchange = {
  provider: string
  api: string
  fileHash: string
  total: number | null
  available: number | null
  more: boolean | null
  rows: Row[]
}
type Validator = (cell: StructureRecord) => unknown
type Reduce = (formula: string) => string

export const fileKey = (hash: string) => hash.slice(0, 16)

function vec(a: unknown): a is Vec {
  return Array.isArray(a) && a.length === 3 && a.every(Number.isFinite)
}
function obj(a: unknown): a is Record<string, unknown> {
  return typeof a === 'object' && a !== null && !Array.isArray(a)
}
function num(x: unknown) {
  return typeof x === 'number' && Number.isFinite(x) ? x : null
}
function size(x: unknown) {
  return typeof x === 'number' && Number.isSafeInteger(x) && x >= 0 ? x : null
}
function cross([a, b, c]: Vec, [x, y, z]: Vec): Vec {
  return [b * z - c * y, c * x - a * z, a * y - b * x]
}
function dot([a, b, c]: Vec, [x, y, z]: Vec) {
  return a * x + b * y + c * z
}

function periodic(a: Record<string, unknown>) {
  const lattice = a.lattice_vectors
  if (
    !vec(a.dimension_types) ||
    !a.dimension_types.every((n) => n === 1) ||
    (a.nperiodic_dimensions != null && a.nperiodic_dimensions !== 3)
  )
    throw Error('Requires three periodic dimensions')
  if (!Array.isArray(lattice) || lattice.length !== 3 || !lattice.every(vec))
    throw Error('No complete lattice vectors')
  if (
    !Array.isArray(a.structure_features) ||
    a.structure_features.length ||
    a.assemblies != null
  )
    throw Error('Requires fully occupied, ordered sites')
  const named = new Map<string, string>()
  if (!Array.isArray(a.species)) throw Error('Missing species')
  for (const t of a.species) {
    if (
      !obj(t) ||
      typeof t.name !== 'string' ||
      named.has(t.name) ||
      !Array.isArray(t.chemical_symbols) ||
      t.chemical_symbols.length !== 1 ||
      typeof t.chemical_symbols[0] !== 'string' ||
      !Array.isArray(t.concentration) ||
      t.concentration.length !== 1 ||
      t.concentration[0] !== 1
    )
      throw Error('Invalid or mixed occupancy')
    named.set(t.name, t.chemical_symbols[0])
  }
  const labels = a.species_at_sites,
    xyz = a.cartesian_site_positions
  if (
    !Array.isArray(labels) ||
    labels.length !== a.nsites ||
    labels.length > 512 ||
    !Array.isArray(xyz) ||
    xyz.length !== labels.length ||
    !xyz.every(vec)
  )
    throw Error('Incomplete site coordinates or over 512 sites')
  const species = labels.map((n) => {
    const el = named.get(n)
    if (!el) throw Error('Unresolved site species')
    return el
  })
  const basis = lattice.slice()
  if (dot(basis[0], cross(basis[1], basis[2])) < 0)
    [basis[0], basis[1]] = [basis[1], basis[0]]
  const dual = basis.map((_, i) =>
    cross(basis[(i + 1) % 3], basis[(i + 2) % 3]),
  )
  const v = dot(dual[0], basis[0])
  if (v < 1e-8) throw Error('Singular lattice')
  return {
    lattice: basis,
    species,
    coords: xyz.map((p) => dual.map((n) => dot(n, p) / v)),
  }
}

function native(a: Record<string, unknown>) {
  const g = a.geometry,
    coords = a.positions_fractional,
    multiplicities = a.composition
  if (
    !Array.isArray(g) ||
    g.length !== 6 ||
    !g.every(Number.isFinite) ||
    g.some((n, i) => n <= 0 || (i > 2 && n >= 180))
  )
    throw Error('Incomplete lattice parameters')
  if (
    !Array.isArray(a.species) ||
    !Array.isArray(multiplicities) ||
    a.species.length !== multiplicities.length ||
    !Array.isArray(coords) ||
    !coords.every(vec) ||
    coords.length > 512 ||
    !multiplicities.every((n) => size(n) && n <= 512) ||
    multiplicities.reduce((n, x) => n + x, 0) !== coords.length
  )
    throw Error('Inconsistent atomic counts')
  const species = a.species.flatMap((s, i) => {
    if (typeof s !== 'string' || !/^[A-Z][a-z]?$/.test(s))
      throw Error('Unsupported species')
    return Array<string>(multiplicities[i]).fill(s)
  })
  const [x, y, z] = g
  const [alpha, beta, gamma] = g.slice(3).map((n) => (n * Math.PI) / 180)
  const cx = z * Math.cos(beta),
    cy = (z * Math.cos(alpha) - cx * Math.cos(gamma)) / Math.sin(gamma)
  const cz2 = z * z - cx * cx - cy * cy
  if (!(cz2 > 0)) throw Error('Invalid cell angles')
  const lattice = [
    [x, 0, 0],
    [y * Math.cos(gamma), y * Math.sin(gamma), 0],
    [cx, cy, Math.sqrt(cz2)],
  ]
  return { species, coords, lattice }
}

// A response file stays local. Ignore all provider-supplied next links and URLs.
// Namespace external records and retain file identity, even if a source reuses IDs.
export function parseExchange(
  data: unknown,
  fileHash: string,
  validate: Validator,
  reduced: Reduce,
): Exchange {
  if (!/^[a-f0-9]{64}$/.test(fileHash)) throw Error('Invalid file digest')
  const standard = obj(data),
    meta = standard && obj(data.meta) ? data.meta : {}
  const provider =
    standard && obj(meta.provider)
      ? meta.provider.prefix
      : standard
        ? ''
        : 'aflow'
  const items = standard ? data.data : data
  if (
    typeof provider !== 'string' ||
    !/^[a-z0-9_]{1,30}$/.test(provider) ||
    !Array.isArray(items) ||
    !items.length ||
    items.length > 500 ||
    (standard &&
      (!/^1\.\d+\.\d+$/.test(String(meta.api_version)) || data.errors != null))
  )
    throw Error(
      'Supply an OPTIMADE v1 structure response or AFLUX JSON array of 1–500 records.',
    )
  const api = standard ? 'OPTIMADE ' + meta.api_version : 'AFLUX'
  const seen = new Set<string>()
  const rows = items.map((r, i): Row => {
    if (!obj(r)) throw Error('Invalid record at ' + i)
    const rawId = standard ? r.id : r.auid
    if (
      typeof rawId !== 'string' ||
      !/^[a-zA-Z0-9:_.-]{1,86}$/.test(rawId) ||
      (!standard && !/^aflow:[0-9a-f]{16}$/.test(rawId)) ||
      seen.has(rawId)
    )
      throw Error('Missing, unsupported or duplicate source identifier at ' + i)
    seen.add(rawId)
    const a = standard ? r.attributes : r
    if (!obj(a) || (standard && r.type !== 'structures'))
      throw Error('Expected structure records')
    const label = standard ? a.chemical_formula_reduced : a.compound
    const formula =
      typeof label === 'string' &&
      label.length <= 80 &&
      /^[A-Za-z0-9]+$/.test(label)
        ? label
        : ''
    const gap = standard ? null : num(a.Egap)
    const formation = standard ? null : num(a.enthalpy_formation_atom)
    const row = {
      id: rawId,
      lookupId: 'ext:' + provider + ':' + fileKey(fileHash) + ':' + rawId,
      formula,
      sites: standard
        ? (size(a.nsites) ?? 0)
        : Array.isArray(a.positions_fractional)
          ? a.positions_fractional.length
          : 0,
      gap,
      formation,
    }
    try {
      const cell = standard ? periodic(a) : native(a)
      const counts = new Map<string, number>()
      for (const element of cell.species)
        counts.set(element, (counts.get(element) ?? 0) + 1)
      const whole = Array.from(counts, ([k, n]) => k + n).join('')
      if (reduced(whole) !== reduced(formula))
        throw Error('Composition and sites disagree')
      const sg = standard ? a.space_group_it_number : a.spacegroup_relax
      if (sg != null && (!size(sg) || Number(sg) > 230))
        throw Error('Invalid space group')
      const entry: StructureRecord = {
        id: row.lookupId,
        source: provider,
        method: api,
        ordinal: i,
        formula,
        credit:
          provider +
          ' · ' +
          api +
          ' · ' +
          rawId +
          ' · file SHA-256 ' +
          fileHash +
          ' · local import, retain the source citation and terms.',
        cell,
        sg: size(sg),
        gap,
      }
      validate(entry)
      return { ...row, cell: entry }
    } catch (e) {
      return {
        ...row,
        reason: e instanceof Error ? e.message : 'Invalid geometry',
      }
    }
  })
  return {
    provider,
    api,
    fileHash,
    total: size(meta.data_returned),
    available: size(meta.data_available),
    more:
      typeof meta.more_data_available === 'boolean'
        ? meta.more_data_available
        : null,
    rows,
  }
}

export function providerLinks(canonical: string) {
  const species = canonical.match(/[A-Z][a-z]?/g)
  if (
    !species ||
    species.length > 10 ||
    !/^([A-Z][a-z]?[1-9]\d*)+$/.test(canonical)
  )
    throw Error('Use one to ten elements')
  const formula = canonical.replace(/(?<![0-9])1(?![0-9])/g, '')
  const nomad =
    'https://nomad-lab.eu/optimade/app/calculations/v1/structures?filter=' +
    encodeURIComponent('chemical_formula_reduced="' + formula + '"') +
    '&page_limit=25'
  const aflow =
    'https://aflow.org/API/aflux/?species(' +
    species.join(',') +
    '),nspecies(' +
    species.length +
    '),auid,compound,geometry,positions_fractional,composition,Egap,spacegroup_relax,enthalpy_formation_atom,$paging(1,25)'
  return { nomad, aflow }
}
