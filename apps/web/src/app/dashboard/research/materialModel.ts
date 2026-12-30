export const sources = ['pbe', 'bulk', '2d', 'mp', 'oqmd'] as const
export type SourceKey = (typeof sources)[number]
export type Archive = {
  source: SourceKey
  label: string
  doi: string
  url: string
  sha256: string
  rows: number
  raw: number
  compositions: number
  excluded: Record<string, number>
  files?: [string, string, number][]
}
export type MaterialRow = {
  source: SourceKey
  id: string
  formula: string
  composition: string
  system: string
  sg: number | null
  sites: number
  gap: number | null
  formation: number | null
  hull: number | null
  method: string
  ordinal: number
  shard: number | null
  cell_digest: string | null
}
export type BinaryRow = [string, string, number, number | null, number]
export type Materials = {
  sources: Record<SourceKey, Archive>
  formulas: Record<string, string>
  rows: MaterialRow[]
  systems: Record<string, BinaryRow[]>
}
export type Mounts = Partial<Record<SourceKey, 'absent' | 'ready' | 'invalid'>>
export type Filter = {
  formula: string
  identifier: string
  element: string
  gap_min: string
  gap_max: string
  max_hull: string
  space_group: string
}
export const initial: Filter = {
  formula: 'GaAs',
  identifier: '',
  element: '',
  gap_min: '',
  gap_max: '',
  max_hull: '',
  space_group: '',
}
const elements = new Set(
  'H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og'.split(
    ' ',
  ),
)
export function counts(formula: string) {
  const matches = Array.from(
    formula.matchAll(/([A-Z][a-z]?)([1-9][0-9]{0,3})?/g),
  )
  if (
    !matches.length ||
    formula.length > 80 ||
    matches.map((m) => m[0]).join('') !== formula
  )
    throw Error(
      'Enter a plain formula with whole numbers, such as GaAs or SiO2.',
    )
  const c: Record<string, number> = {}
  for (const [, s, n] of matches) {
    if (!elements.has(s))
      throw Error('Unknown element ' + s + '. Check capitalization.')
    c[s] = (c[s] ?? 0) + Number(n || 1)
  }
  return c
}
function gcd(a: number, b: number): number {
  return b ? gcd(b, a % b) : a
}
export function reduced(formula: string) {
  const c = counts(formula)
  const d = Object.values(c).reduce(gcd)
  return Object.keys(c)
    .sort()
    .map((k) => k + c[k] / d)
    .join('')
}
export function display(key: string) {
  return key.replace(/(?<![0-9])1(?![0-9])/g, '')
}
export function request(filter: Filter) {
  const formula = filter.formula.trim() || undefined
  const identifier = filter.identifier.trim() || undefined
  const element = filter.element.trim() || undefined
  if (formula) reduced(formula)
  if (identifier && !/^[A-Za-z0-9_-]{1,48}$/.test(identifier))
    throw Error('Check the source identifier.')
  if (element && !elements.has(element))
    throw Error('Use an element symbol such as Si.')
  function numeric(text: string, group = false) {
    if (!text.trim()) return undefined
    const n = Number(text)
    if (
      !Number.isFinite(n) ||
      n < 0 ||
      n > (group ? 230 : 100) ||
      (group && (!Number.isInteger(n) || n < 1))
    )
      throw Error(
        group
          ? 'Space group must be a whole number from 1 to 230.'
          : 'Use energy bounds from 0 to 100.',
      )
    return n
  }
  const gap_min = numeric(filter.gap_min),
    gap_max = numeric(filter.gap_max)
  if (gap_min !== undefined && gap_max !== undefined && gap_min > gap_max)
    throw Error('The lower gap bound exceeds the upper bound.')
  return {
    formula,
    identifier,
    element,
    gap_min,
    gap_max,
    space_group: numeric(filter.space_group, true),
    max_hull: numeric(filter.max_hull),
  }
}
export function localSearch(
  data: Materials,
  source: SourceKey,
  filter: Filter,
) {
  const f = request(filter)
  const key = f.formula ? reduced(f.formula) : undefined
  return data.rows
    .filter(
      (r) =>
        r.source === source &&
        (!key || r.composition === key) &&
        (!f.identifier || r.id === f.identifier) &&
        (!f.element || r.system.split('-').includes(f.element)) &&
        (!f.space_group || r.sg === f.space_group) &&
        (f.gap_min === undefined || (r.gap !== null && r.gap >= f.gap_min)) &&
        (f.gap_max === undefined || (r.gap !== null && r.gap <= f.gap_max)) &&
        (f.max_hull === undefined ||
          (r.hull !== null && r.hull >= 0 && r.hull <= f.max_hull)),
    )
    .sort(
      (a, b) =>
        (key ? (a.formation ?? Infinity) - (b.formation ?? Infinity) : 0) ||
        (a.id < b.id ? -1 : a.id > b.id ? 1 : 0),
    )
}

export type Point = {
  x: number
  y: number
  key: string
  id: string
  reported: number | null
  n: number
}
export function envelope(system: string, records: BinaryRow[]) {
  const [a, b] = system.split('-')
  const points = records
    .map(([key, id, y, reported, n]) => {
      const c = counts(key)
      if (Object.keys(c).some((s) => s !== a && s !== b) || !Number.isFinite(y))
        throw Error('Invalid binary record')
      return {
        key,
        id,
        x: (c[b] || 0) / ((c[a] || 0) + (c[b] || 0)),
        y,
        reported,
        n,
      }
    })
    .sort((u, v) => u.x - v.x || u.y - v.y)
  if (points[0]?.x !== 0 || points.at(-1)?.x !== 1)
    throw Error('Missing elemental reference')
  const hull: Point[] = []
  for (const p of points) {
    if (hull.at(-1)?.x === p.x) continue
    while (hull.length >= 2) {
      const l = hull.at(-2)!,
        m = hull.at(-1)!
      const area = (m.x - l.x) * (p.y - l.y) - (m.y - l.y) * (p.x - l.x)
      if (area > 1e-12) break
      hull.pop()
    }
    hull.push(p)
  }
  return { points, hull }
}
export function mixture(hull: Point[], x: number) {
  if (!Number.isFinite(x) || x < 0 || x > 1)
    throw Error('Use a fraction between 0 and 1')
  const i = Math.max(
    1,
    hull.findIndex((p) => p.x >= x),
  )
  const left = hull[i - 1],
    right = hull[i],
    weight = (x - left.x) / (right.x - left.x)
  return {
    x,
    left,
    right,
    leftFraction: 1 - weight,
    rightFraction: weight,
    energy: left.y + (right.y - left.y) * weight,
  }
}
