import type { FamilyCatalog } from './families'
import type { LinkRow } from './Screen'

export const grades = {
  close: 'Close only',
  matched: 'Close or loose',
  all: 'All, including unresolved',
}
export const windows = [0, 50, 100, 200]
export const separations = [0.05, 0.1, 0.5]
export type Settings = {
  grade: keyof typeof grades
  window: number
  separation: number
}
export const primary: Settings = { grade: 'close', window: 0, separation: 0.1 }
export const credit =
  'Alexandria PBE 2025.07.02, Cavignac et al., doi:10.1088/2515-7639/ae6620, CC BY 4.0 https://creativecommons.org/licenses/by/4.0/. NIST JARVIS-DFT https://jarvis.nist.gov/ (Figshare 38521619 and 64391379). SPECTRA matched structures and compared within-composition gap differences.'
export const inputs = {
  links: '2037a9e78e10f9801ea37917ffaf58540cc47075781f35d18d2ab52640b93714',
  geometry: 'c782053d7e5d0d49261f932b3ef924d24f3c1b499384e385832e278a095e7c5c',
  families: 'd7d08a221594ce8574386aaaa93c42ad9dfa0b01f1fba264582f04b5a8efa473',
}
type Match = { geometry: string; volume_ratio: number }
type End = Pick<
  LinkRow,
  'id' | 'jid' | 'sg' | 'gap' | 'opt' | 'mbj' | 'shard' | 'ordinal'
> &
  Match & { formation: number | null }
export type Family = {
  key: string
  system: string
  minimum: number | null
  rows: End[]
}
export type Pair = Omit<Family, 'rows'> & { low: End; high: End }
export interface Source {
  links: LinkRow[]
  families: FamilyCatalog
  geometry: Record<string, Match>
}

export function join({ links, families, geometry }: Source): Family[] {
  const c = families.columns
  const familiesByKey = new Map<string, Family>()
  const phases = new Map<string, { key: string; i: number }>()
  if (
    families.links !== inputs.links ||
    links.length !== 4646 ||
    families.keys.length !== 4123 ||
    families.offsets[0] !== 0 ||
    families.offsets[families.keys.length] !== 24796 ||
    Object.values(c).some((column) => column.length !== 24796)
  )
    throw Error('Unexpected family catalog')
  families.keys.forEach((key, j) => {
    const system = key.match(/[A-Z][a-z]?/g)?.join('-')
    if (!system || familiesByKey.has(key)) throw Error('Invalid composition')
    let minimum: number | null = Infinity
    for (let i = families.offsets[j]; i < families.offsets[j + 1]; i++) {
      const id = 'agm' + String(c.id[i]).padStart(9, '0')
      if (phases.has(id)) throw Error('Duplicate PBE ID')
      phases.set(id, { key, i })
      const e = c.formation[i]
      if (e !== null && !Number.isFinite(e))
        throw Error('Invalid formation energy')
      minimum = e === null || minimum === null ? null : Math.min(minimum, e)
    }
    if (minimum === Infinity) throw Error('Empty family')
    familiesByKey.set(key, { key, system, minimum, rows: [] })
  })
  const jids = new Set<string>()
  for (const {
    id,
    jid,
    sg,
    gap,
    opt,
    mbj,
    shard,
    ordinal,
    composition,
  } of links) {
    const family = familiesByKey.get(composition),
      phase = phases.get(id),
      g = geometry[id]
    if (
      !family ||
      !phase ||
      phase.key !== composition ||
      jids.has(jid) ||
      family.rows.some((r) => r.sg === sg) ||
      !g ||
      !['close', 'loose', 'unresolved'].includes(g.geometry) ||
      !(g.volume_ratio > 0) ||
      ![gap, opt, mbj, g.volume_ratio].every(Number.isFinite) ||
      Math.min(opt, mbj) < 0.1 ||
      c.sg[phase.i] !== sg ||
      c.gap[phase.i] !== gap ||
      c.shard[phase.i] !== shard ||
      c.ordinal[phase.i] !== ordinal
    )
      throw Error('Inconsistent source link: ' + id)
    jids.add(jid)
    family.rows.push({
      id,
      jid,
      sg,
      gap,
      opt,
      mbj,
      shard,
      ordinal,
      geometry: g.geometry,
      volume_ratio: g.volume_ratio,
      formation: c.formation[phase.i],
    })
  }
  return [...familiesByKey.values()].sort((a, b) => (a.key < b.key ? -1 : 1))
}

export function select(
  families: Family[],
  { grade, window, separation }: Settings,
): Pair[] {
  if (
    !Object.keys(grades).includes(grade) ||
    !windows.includes(window) ||
    !separations.includes(separation)
  )
    throw Error('Invalid study controls')
  const pairs: Pair[] = []
  for (const { key, system, minimum, rows } of families) {
    let low: End | undefined, high: End | undefined
    for (const r of rows) {
      if (
        grade !== 'all' &&
        r.geometry !== 'close' &&
        !(grade === 'matched' && r.geometry === 'loose')
      )
        continue
      if (
        window &&
        (minimum === null ||
          r.formation === null ||
          (r.formation - minimum) * 1000 > window + 1e-9)
      )
        continue
      if (!low || r.gap < low.gap || (r.gap === low.gap && r.sg < low.sg))
        low = r
      if (!high || r.gap > high.gap || (r.gap === high.gap && r.sg < high.sg))
        high = r
    }
    if (low && high && high.gap - low.gap >= separation - 1e-10)
      pairs.push({ key, system, minimum, low, high })
  }
  return pairs
}

function generator(seed: number) {
  return () => {
    seed ^= seed << 13
    seed ^= seed >>> 17
    seed ^= seed << 5
    return (seed >>> 0) / 4294967296
  }
}

function interval(values: number[]) {
  values.sort((a, b) => a - b)
  const q = (p: number) => {
    const offset = (values.length - 1) * p,
      i = Math.floor(offset)
    return values[i] + (offset - i) * (values[i + 1] - values[i])
  }
  return [q(0.025), q(0.975)]
}

function uncertainty(groups: Map<string, number[]>) {
  if (groups.size < 10) return null
  const rows = [...groups.keys()].sort().map((k) => groups.get(k)!)
  const rng = generator(8219),
    flips = generator(8221)
  const opt = [],
    mbj = [],
    difference = []
  for (let trial = 0; trial < 2000; trial++) {
    let n = 0,
      x = 0,
      y = 0
    for (let j = 0; j < rows.length; j++) {
      const r = rows[Math.floor(rng() * rows.length)]
      n += r[0]
      x += r[1]
      y += r[2]
    }
    opt.push(x / n)
    mbj.push(y / n)
    difference.push((y - x) / n)
  }
  const centered = rows.map(([n, x]) => 2 * x - n),
    observed = centered.reduce((a, b) => a + b, 0)
  let count = 1
  for (let trial = 0; trial < 4999; trial++) {
    let s = 0
    for (const value of centered) s += flips() < 0.5 ? -value : value
    if (s >= observed) count++
  }
  return {
    opt: interval(opt),
    mbj: interval(mbj),
    difference: interval(difference),
    tail: count / 5000,
  }
}

export function summary(pairs: Pair[]) {
  const groups = new Map<string, number[]>()
  const n = pairs.length
  function measure(field: 'opt' | 'mbj') {
    let same = 0,
      reversed = 0,
      tied = 0,
      total = 0
    for (const { low, high, system } of pairs) {
      const delta = high[field] - low[field]
      if (delta > 0) same++
      else if (delta < 0) reversed++
      else tied++
      total += Math.abs(delta - (high.gap - low.gap))
      const g = groups.get(system) ?? [0, 0, 0]
      if (field === 'opt') g[0]++
      g[field === 'opt' ? 1 : 2] += (Math.sign(delta) + 1) / 2
      groups.set(system, g)
    }
    return {
      same,
      reversed,
      tied,
      score: n ? (same + tied / 2) / n : null,
      mae: n ? total / n : null,
    }
  }
  const opt = measure('opt'),
    mbj = measure('mbj')
  return { n, systems: groups.size, opt, mbj, uncertainty: uncertainty(groups) }
}

export function packet(
  settings: Settings,
  pairs: Pair[],
  selected: string | null,
) {
  if (pairs.length ? !pairs.some((p) => p.key === selected) : selected !== null)
    throw Error('Invalid selected composition')
  return {
    schema: 'spectra.phase-concordance.v1',
    credit,
    inputs,
    settings,
    selected,
    summary: summary(pairs),
    pairs,
    units:
      'Gaps in eV, formation and minimum in eV/atom. Window in meV/atom, 0 means unrestricted.',
    protocol: 'research/phase_concordance.md',
  }
}
