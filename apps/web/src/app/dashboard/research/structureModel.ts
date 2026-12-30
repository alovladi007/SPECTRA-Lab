/** Fractional row coordinates, row lattice vectors in Å, three periodic axes. */
export type Vec = [number, number, number]
export type Lattice = [Vec, Vec, Vec]
export type Cell = { lattice: Lattice; species: string[]; coords: Vec[] }
export type Edit = { site: number; to: string | null }
export type Settings = {
  repeats: Vec
  focus: number
  cutoff: number
  edits: Edit[]
  pair?: [number, number]
}
export type Site = {
  original: string
  element: string | null
  fractional: Vec
  xyz: Vec
  source: number
  copy: Vec
}
export type Neighbor = {
  site: number
  image: Vec
  delta: Vec
  distance: number
  element: string
}
export const maxSites = 512
export const maxBytes = 2 * 1024 * 1024
export const elements = (
  'H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr ' +
  'Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu ' +
  'Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og'
).split(' ')

function triple(fn: (i: number) => number): Vec {
  return [fn(0), fn(1), fn(2)]
}
export function shift(a: Vec, b: Vec): Vec {
  return triple((i) => a[i] + b[i])
}
export function minus(a: Vec, b: Vec): Vec {
  return triple((i) => a[i] - b[i])
}
export function times(v: Vec, n: number): Vec {
  return triple((i) => v[i] * n)
}
function cross(a: Vec, b: Vec): Vec {
  return triple((i) => {
    const j = (i + 1) % 3,
      k = (i + 2) % 3
    return a[j] * b[k] - a[k] * b[j]
  })
}
function dot(a: Vec, b: Vec) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
export function cartesian(m: Lattice, f: Vec): Vec {
  return triple((i) => m[0][i] * f[0] + m[1][i] * f[1] + m[2][i] * f[2])
}
function volume([a, b, c]: Lattice) {
  return dot(a, cross(b, c))
}
function reciprocal(m: Lattice) {
  const v = volume(m)
  if (!(v > 0)) throw Error('Use a nonsingular right-handed lattice.')
  return m.map((_, i) => times(cross(m[(i + 1) % 3], m[(i + 2) % 3]), 1 / v))
}
export function angle(a: Vec, b: Vec) {
  return (Math.atan2(Math.hypot(...cross(a, b)), dot(a, b)) * 180) / Math.PI
}
export function metrics(lattice: Lattice) {
  return {
    lengths: triple((i) => Math.hypot(...lattice[i])),
    angles: triple((i) => angle(lattice[(i + 1) % 3], lattice[(i + 2) % 3])),
    volume: volume(lattice),
  }
}
function vector(value: unknown): value is Vec {
  return (
    Array.isArray(value) && value.length === 3 && value.every(Number.isFinite)
  )
}
function matrix(value: unknown): value is Lattice {
  return Array.isArray(value) && value.length === 3 && value.every(vector)
}
function record(v: unknown): v is Record<string, unknown> {
  return v !== null && typeof v === 'object' && !Array.isArray(v)
}
function atom(v: unknown): v is string {
  return typeof v === 'string' && elements.includes(v)
}
function index(i: number, n: number) {
  return Number.isInteger(i) && i >= 0 && i < n
}
export function normalize(raw: unknown): Cell {
  if (!record(raw))
    throw Error('Supply a lattice, species and fractional coordinates.')
  const { lattice, species, coords } = raw
  if (!matrix(lattice) || lattice.some((row) => Math.hypot(...row) > 1000))
    throw Error('Provide three finite lattice vectors of at most 1,000 Å.')
  const tolerance = 1e-6
  const margins = reciprocal(lattice).map((v) => Math.hypot(...v) * tolerance)
  if (!margins.every((m) => m < 0.5))
    throw Error(
      'Cell faces are too close to distinguish periodic sites at this precision.',
    )
  if (
    !Array.isArray(species) ||
    !species.every(atom) ||
    !species.length ||
    species.length > maxSites
  )
    throw Error('Use 1 to 512 fully occupied sites with valid element symbols.')
  if (
    !Array.isArray(coords) ||
    coords.length !== species.length ||
    !coords.every(vector)
  )
    throw Error('Each site needs three finite fractional coordinates.')
  const wrapped = coords.map((row) =>
    triple((i) => {
      if (Math.abs(row[i]) > 1e5)
        throw Error('Fractional coordinate out of range.')
      const f = row[i] - Math.floor(row[i])
      return f === 1 ? 0 : f
    }),
  )
  // A coincident site's fractional projection on every axis must fall
  // inside the corresponding dual-vector bound modulo an integer.
  for (let i = 0; i < wrapped.length; i++) {
    site: for (let j = 0; j < i; j++) {
      for (let k = 0; k < 3; k++) {
        const gap = Math.abs(wrapped[i][k] - wrapped[j][k])
        if (gap > margins[k] && 1 - gap > margins[k]) continue site
      }
      const d = minus(wrapped[i], wrapped[j])
      const p = cartesian(
        lattice,
        triple((k) => d[k] - Math.round(d[k])),
      )
      if (Math.hypot(...p) < tolerance)
        throw Error('Two sites coincide under periodic boundary conditions.')
    }
  }
  return { lattice, species, coords: wrapped }
}

function number(s: string): number {
  if (
    !/^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?$/.test(s) ||
    !Number.isFinite(+s)
  )
    throw Error('Expected a finite decimal value in POSCAR.')
  return +s
}
/** Geometry-only VASP 5+ records. No silent removal of constraints or velocity blocks. */
export function parsePoscar(text: string): Cell {
  const lines = text
    .replace(/^\uFEFF/, '')
    .trimEnd()
    .split(/\r?\n/)
  if (lines.length < 9)
    throw Error('Expected a VASP 5+ POSCAR or structure JSON.')
  const fields = (i: number) => lines[i].trim().split(/\s+/)
  const point = (i: number) => {
    const row = fields(i).map(number)
    if (!vector(row)) throw Error('Expected three components per POSCAR row.')
    return row
  }
  const scale = number(lines[1].trim())
  if (scale <= 0) throw Error('Use one positive POSCAR scale factor.')
  const lattice = [2, 3, 4].map((i) => times(point(i), scale))
  if (!matrix(lattice)) throw Error('Invalid lattice vectors.')
  const names = fields(5),
    counts = fields(6).map(number)
  if (
    !names.every(atom) ||
    names.length !== counts.length ||
    new Set(names).size !== names.length ||
    counts.some((n) => !Number.isInteger(n) || n < 1)
  )
    throw Error('Each unique element needs one positive integer count.')
  const n = counts.reduce((a, b) => a + b, 0)
  const mode = lines[7].trim().toLowerCase()
  if (!['direct', 'cartesian'].includes(mode))
    throw Error(
      'Choose Direct or Cartesian coordinates without selective dynamics.',
    )
  if (n > maxSites || n + 8 !== lines.length)
    throw Error(
      'Check the site count, 512-site limit and trailing POSCAR data.',
    )
  const species = names.flatMap((name, i) =>
    Array<string>(counts[i]).fill(name),
  )
  const dual = reciprocal(lattice)
  const coords = species.map((_, i) => {
    const p = point(8 + i)
    return mode === 'direct' ? p : triple((k) => dot(dual[k], times(p, scale)))
  })
  return normalize({ lattice, species, coords })
}

export function initialSettings(): Settings {
  return { repeats: [1, 1, 1], focus: 0, cutoff: 3.5, edits: [] }
}
export function supercell(cell: Cell, { repeats, edits }: Settings) {
  if (!vector(repeats) || !repeats.every((i) => index(i - 1, 4)))
    throw Error('Use 1 to 4 repeats on each axis.')
  const [a, b, c] = repeats
  const count = a * b * c * cell.species.length
  if (count > maxSites) throw Error('The supercell exceeds 512 sites.')
  const lattice = cell.lattice.map((v, i) => times(v, repeats[i])) as Lattice
  if (lattice.some((v) => Math.hypot(...v) > 1000))
    throw Error('Supercell vectors must be at most 1,000 Å.')
  const sites: Site[] = []
  for (let i = 0; i < a; i++)
    for (let j = 0; j < b; j++)
      for (let k = 0; k < c; k++) {
        const copy: Vec = [i, j, k]
        cell.coords.forEach((p, source) => {
          const fractional = triple(
            (axis) => (copy[axis] + p[axis]) / repeats[axis],
          )
          const original = cell.species[source]
          sites.push({
            original,
            element: original,
            source,
            copy,
            fractional,
            xyz: cartesian(lattice, fractional),
          })
        })
      }
  if (!Array.isArray(edits) || edits.length > count)
    throw Error('Invalid defect list.')
  const changed = new Set<number>()
  for (const { site, to } of edits) {
    if (
      !index(site, count) ||
      changed.has(site) ||
      (to !== null && !atom(to)) ||
      to === sites[site].original
    )
      throw Error('Use one vacancy or substitution per changed site.')
    changed.add(site)
    sites[site].element = to
  }
  const occupied = sites.filter((s) => s.element !== null)
  if (!occupied.length) throw Error('Keep at least one occupied site.')
  const structure: Cell = {
    lattice,
    species: occupied.map((s) => s.element as string),
    coords: occupied.map((s) => s.fractional),
  }
  return { lattice, sites, structure, ...metrics(lattice) }
}
export type Frame = ReturnType<typeof supercell>

/** All periodic images through the inclusive radius, including translated self images.
 * For any Cartesian contact d, |d · b_i| <= R |b_i| bounds each image offset.
 * The dual vectors b_i exclude the conventional factor of 2π. */
export function neighbors(
  frame: Frame,
  focus: number,
  cutoff: number,
): Neighbor[] {
  if (!index(focus, frame.sites.length)) throw Error('Unknown focus site.')
  if (!Number.isFinite(cutoff) || cutoff < 0.5 || cutoff > 6)
    throw Error('Choose a cutoff from 0.5 to 6 Å.')
  const bounds = reciprocal(frame.lattice).map(
    (v) => (cutoff + 1e-9) * Math.hypot(...v),
  )
  // Bound actual work, not a preset cell angle. Very skew cells may
  // legitimately have a small face separation yet few candidate images.
  const candidates = bounds.reduce(
    (n, b) => n * (Math.floor(2 * b) + 1),
    frame.structure.species.length,
  )
  if (candidates > 2_000_000)
    throw Error(
      'Too many candidate images. Use a reduced lattice basis or smaller radius.',
    )
  const center = frame.sites[focus].fractional
  const rows: Neighbor[] = []
  frame.sites.forEach(({ fractional, element }, site) => {
    if (!element) return
    const f = minus(fractional, center)
    const lo = triple((i) => Math.ceil(-bounds[i] - f[i]))
    const hi = triple((i) => Math.floor(bounds[i] - f[i]))
    for (let i = lo[0]; i <= hi[0]; i++)
      for (let j = lo[1]; j <= hi[1]; j++)
        for (let k = lo[2]; k <= hi[2]; k++) {
          if (site === focus && !i && !j && !k) continue
          const image: Vec = [i || 0, j || 0, k || 0]
          const delta = cartesian(frame.lattice, shift(f, image))
          const distance = Math.hypot(...delta)
          if (distance <= cutoff + 1e-9) {
            if (rows.length >= 4096)
              throw Error(
                'More than 4,096 contacts. Reduce the radius or check the cell units.',
              )
            rows.push({ site, element, image, delta, distance })
          }
        }
  })
  return rows.sort(
    (a, b) =>
      Math.round(a.distance * 1e10) - Math.round(b.distance * 1e10) ||
      a.site - b.site ||
      a.image[0] - b.image[0] ||
      a.image[1] - b.image[1] ||
      a.image[2] - b.image[2],
  )
}

export function census(species: string[]) {
  const counts = new Map<string, number>()
  for (const el of species) counts.set(el, (counts.get(el) ?? 0) + 1)
  return Array.from(counts, ([element, count]) => ({ element, count }))
}
export function formula(species: string[], reduced = false) {
  const counts = census(species)
  const gcd = (a: number, b: number): number => (b ? gcd(b, a % b) : a)
  const divisor = reduced ? counts.map((e) => e.count).reduce(gcd) : 1
  return counts
    .map(
      ({ element, count }) =>
        element + (count === divisor ? '' : count / divisor),
    )
    .join('')
}

export type StructureRecord = {
  id: string
  formula: string
  sg: number | null
  source?: string
  credit?: string
  cell_digest?: string
  method: string
  gap: number | null
  cell: { lattice: number[][]; species: string[]; coords: number[][] }
  ordinal: number
}
export type Source = {
  id: string
  cell: Cell
  credit: string
  description: string
  warning?: string
  metadata?: Omit<StructureRecord, 'id' | 'cell' | 'credit'>
}
export type Study = { source: Source; settings: Settings }
export const alexandria =
  'Adapted from Cavignac et al., Alexandria PBE 2025.07.02, https://doi.org/10.1088/2515-7639/ae6620, CC BY 4.0 https://creativecommons.org/licenses/by/4.0/'
export const jarvis =
  'Adapted from K. Choudhary, JARVIS-DFT 3D v11, https://doi.org/10.6084/m9.figshare.6815699.v11, CC BY 4.0 https://creativecommons.org/licenses/by/4.0/'

export function fromRecord({
  id,
  cell,
  formula,
  sg,
  method,
  gap,
  ordinal,
  source,
  credit,
  cell_digest,
}: StructureRecord): Source {
  const label =
    source ??
    (id.startsWith('JVASP-')
      ? 'JARVIS bulk'
      : id === 'agm003157600'
        ? 'Alexandria PBE'
        : '')
  const attribution =
    credit ??
    (label === 'JARVIS bulk'
      ? jarvis
      : label === 'Alexandria PBE'
        ? alexandria
        : label)
  if (
    !(id.startsWith('ext:')
      ? /^ext:[a-z0-9_]{1,30}:[a-f0-9]{16}:[A-Za-z0-9._:-]{1,86}$/.test(id)
      : /^[A-Za-z0-9._:-]{1,128}$/.test(id)) ||
    id.startsWith('local-') ||
    (cell_digest !== undefined && !/^[a-f0-9]{64}$/.test(cell_digest)) ||
    !Number.isSafeInteger(ordinal) ||
    ordinal < 0 ||
    (sg !== null && (typeof sg !== 'number' || !index(sg - 1, 230))) ||
    [method, formula, label, attribution].some(
      (s) => typeof s !== 'string' || !s || s.length > 1000 || /[\r\n]/.test(s),
    ) ||
    (gap !== null && !Number.isFinite(gap))
  )
    throw Error('Invalid structure metadata.')
  return {
    id,
    cell: normalize(cell),
    credit: attribution,
    description: formula + (sg === null ? '' : ' · SG ' + sg),
    metadata: {
      formula,
      sg,
      method,
      gap,
      ordinal,
      source: label,
      ...(cell_digest ? { cell_digest } : {}),
    },
  }
}

export function analyze({ source, settings }: Study) {
  const frame = supercell(source.cell, settings)
  const rows = neighbors(frame, settings.focus, settings.cutoff)
  const [a, b] = settings.pair ?? [0, 1]
  if (
    settings.pair &&
    (a === b || ![a, b].every((i) => index(i, Math.min(rows.length, 250))))
  )
    throw Error('Choose two distinct contacts for the angle.')
  const measurement =
    rows.length > 1
      ? { a, b, degrees: angle(rows[a].delta, rows[b].delta) }
      : null
  const vacancies = frame.sites.length - frame.structure.species.length
  const substitutions = settings.edits.length - vacancies
  const abArea = Math.hypot(...cross(frame.lattice[0], frame.lattice[1]))
  return {
    frame,
    rows,
    measurement,
    vacancies,
    substitutions,
    changesPerCm3: (settings.edits.length * 1e24) / frame.volume,
    ...(source.metadata?.source === 'JARVIS 2D'
      ? {
          abAreaAngstrom2: abArea,
          projectedChangesPerCm2: (settings.edits.length * 1e16) / abArea,
        }
      : {}),
  }
}
export type Analysis = ReturnType<typeof analyze>
const format = 'SPECTRA-structure-v1'
export function packet(study: Study) {
  const { frame, rows, ...counts } = analyze(study)
  return {
    format,
    units: {
      length: 'angstrom',
      volume: 'angstrom^3',
      angle: 'degree',
      siteIndex: 'zero-based',
      coords: 'fractional',
    },
    ...study,
    lengths: frame.lengths,
    angles: frame.angles,
    volume: frame.volume,
    ...counts,
    structure: frame.structure,
    occupiedSites: frame.sites.flatMap((s, i) => (s.element ? [i] : [])),
    neighbors: rows,
  }
}

function same(a: unknown, b: unknown): boolean {
  if (a === b) return true
  if (typeof a === 'number' && typeof b === 'number')
    return (
      Number.isFinite(b) && Math.abs(a - b) <= 1e-11 * Math.max(1, Math.abs(a))
    )
  if (Array.isArray(a))
    return (
      Array.isArray(b) &&
      a.length === b.length &&
      a.every((v, i) => same(v, b[i]))
    )
  if (!record(a) || !record(b) || Array.isArray(b)) return false
  return (
    Object.keys(a).length === Object.keys(b).length &&
    Object.keys(a).every((k) => same(a[k], b[k]))
  )
}
function local(cell: Cell, digest: string): Source {
  if (!/^[0-9a-f]{64}$/.test(digest)) throw Error('Invalid input checksum.')
  return {
    id: 'local-' + digest,
    cell,
    credit: 'Local geometry. Verify provenance before redistribution.',
    description: 'Local structure',
  }
}
export function replay(value: unknown, library: Source[]): Study {
  if (
    !record(value) ||
    value.format !== format ||
    !record(value.source) ||
    !record(value.settings) ||
    typeof value.source.id !== 'string'
  )
    throw Error('Unrecognized geometry study.')
  const id = value.source.id
  const source = id.startsWith('local-')
    ? local(normalize(value.source.cell), id.slice(6))
    : library.find((s) => s.id === id)
  if (!source)
    throw Error(
      'Open the referenced structure in the library before restoring this study.',
    )
  const { repeats, focus, cutoff, edits, pair } = value.settings
  if (
    !vector(repeats) ||
    typeof focus !== 'number' ||
    typeof cutoff !== 'number' ||
    !Array.isArray(edits) ||
    edits.length > maxSites
  )
    throw Error('Invalid study settings.')
  const settings: Settings = {
    repeats,
    focus,
    cutoff,
    edits: edits.map((e) => {
      if (
        !record(e) ||
        typeof e.site !== 'number' ||
        !(e.to === null || atom(e.to))
      )
        throw Error('Invalid site change.')
      return { site: e.site, to: e.to }
    }),
  }
  if (pair !== undefined) {
    if (!Array.isArray(pair) || pair.length !== 2)
      throw Error('Invalid angle selection.')
    settings.pair = [pair[0], pair[1]]
  }
  const study = { source, settings }
  if (!same(packet(study), value))
    throw Error(
      'The record differs from the recalculated study. Check its source, settings and results.',
    )
  return study
}

// JSON.parse validates syntax but silently keeps the last copy of a field.
// Inspect decoded keys in each object before trusting a study or provider file.
export function parseStrictJson(
  text: string,
  invalid = 'Invalid JSON.',
): unknown {
  let value: unknown
  try {
    value = JSON.parse(text)
  } catch {
    throw Error(invalid)
  }
  const stack: Set<string>[] = []
  const tokens = /[{}]|"(?:[^"\\]|\\.)*"\s*(:?)/g
  for (const [part, key] of text.matchAll(tokens)) {
    if (part === '{') stack.push(new Set())
    else if (part === '}') stack.pop()
    else if (key) {
      const field = JSON.parse(part.slice(0, -1))
      const keys = stack[stack.length - 1]
      if (keys.has(field)) throw Error('Duplicate JSON fields are not allowed.')
      keys.add(field)
    }
  }
  return value
}

export function readStudy(
  text: string,
  sha256: string,
  library: Source[],
): Study {
  if (text.length > maxBytes) throw Error('Choose a file no larger than 2 MiB.')
  const data = text.trimStart()
  let cell: Cell
  if (data.startsWith('{')) {
    const obj = parseStrictJson(
      data,
      'Invalid JSON. Supply a cell or an exported SPECTRA structure study.',
    )
    if (record(obj) && 'format' in obj) return replay(obj, library)
    if (
      record(obj) &&
      Object.keys(obj).some(
        (k) => !['lattice', 'coords', 'species'].includes(k),
      )
    )
      throw Error('For raw JSON supply only lattice, coords and species.')
    cell = normalize(obj)
  } else {
    cell = parsePoscar(text)
  }
  return { source: local(cell, sha256), settings: initialSettings() }
}

function decimal(n: number) {
  return n.toFixed(15).replace(/\.?0+$/, '') || '0'
}
export function poscar(cell: Cell, id: string) {
  const groups = census(cell.species)
  const row = (p: Vec) => p.map(decimal).join(' ')
  return (
    [
      ('SPECTRA ' + id).slice(0, 40),
      '1.0',
      ...cell.lattice.map(row),
      groups.map((g) => g.element).join(' '),
      groups.map((g) => g.count).join(' '),
      'Direct',
      ...groups.flatMap((g) =>
        cell.coords.filter((_, i) => cell.species[i] === g.element).map(row),
      ),
    ].join('\n') + '\n'
  )
}
/** P1 lists every occupied site. No space group is inferred from a defective cell. */
export function cif(cell: Cell, source: Source) {
  const { lengths, angles } = metrics(cell.lattice)
  return (
    [
      'data_spectra',
      '# Geometry exported by SPECTRA, fractional coordinates. Preserve the study JSON.',
      '# Source ' + source.id,
      '# ' + source.credit,
      ...['a', 'b', 'c'].map(
        (axis, i) => '_cell_length_' + axis + ' ' + decimal(lengths[i]),
      ),
      ...['alpha', 'beta', 'gamma'].map(
        (name, i) => '_cell_angle_' + name + ' ' + decimal(angles[i]),
      ),
      "_symmetry_space_group_name_H-M 'P 1'",
      '_symmetry_Int_Tables_number 1',
      'loop_',
      '_symmetry_equiv_pos_as_xyz',
      "'x,y,z'",
      'loop_',
      '_atom_site_label',
      '_atom_site_type_symbol',
      '_atom_site_fract_x',
      '_atom_site_fract_y',
      '_atom_site_fract_z',
      '_atom_site_occupancy',
      ...cell.species.map((el, i) =>
        [el + (i + 1), el, ...cell.coords[i].map(decimal), '1'].join(' '),
      ),
    ].join('\n') + '\n'
  )
}

export function contactCsv(rows: Neighbor[], focus: number) {
  return (
    [
      'focus_1based,site_1based,element,image_a,image_b,image_c,dx_A,dy_A,dz_A,distance_A',
      ...rows.map((r) =>
        [
          focus + 1,
          r.site + 1,
          r.element,
          ...r.image,
          ...r.delta,
          r.distance,
        ].join(','),
      ),
    ].join('\n') + '\n'
  )
}

type RelaxedRun = { structure: Cell; converged: boolean }
type RelaxationCell = {
  parent: string
  formula: string
  initial: Cell
  nominal: RelaxedRun
  disturbed: RelaxedRun
}

export function structureLibrary(
  structures: StructureRecord[],
  relax: RelaxationCell[],
) {
  const library = structures.map(fromRecord)
  const parents = new Set<string>()
  for (const r of relax) {
    if (!parents.has(r.parent)) {
      parents.add(r.parent)
      library.push({
        id: r.parent,
        description: formula(r.initial.species, true) + ' · Parent',
        cell: normalize(r.initial),
        credit: alexandria,
      })
    }
  }
  for (const r of relax) {
    for (const run of ['nominal', 'disturbed'] as const) {
      const entry = r[run]
      library.push({
        id: r.formula + (run === 'nominal' ? '' : ':disturbed'),
        description:
          r.formula +
          ' · ' +
          (run === 'nominal' ? 'Nominal' : 'Perturbed') +
          ' start',
        cell: normalize(entry.structure),
        credit:
          'SPECTRA CHGNet 0.3.0 calculation on a substitution of ' +
          r.parent +
          '. ' +
          alexandria,
        ...(entry.converged
          ? {}
          : { warning: 'This relaxation stopped without converging.' }),
      })
    }
  }
  return library
}
