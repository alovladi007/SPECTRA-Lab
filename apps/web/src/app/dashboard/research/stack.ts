// Row-vector convention. Integer transformations act on the left of the two
// lattice vectors. The substrate is fixed, the film is deformed homogeneously.
export type Vec = [number, number]
export type Mat = [Vec, Vec]
export type Site = [string, number, number, number]
export interface Layer {
  id: string
  formula: string
  gap: number | null
  lattice: Mat
  sites: Site[]
}
export interface Match {
  bottom: Mat
  top: Mat
  cell: Mat
  area: number
  strains: Vec
  twist: number
  atoms: number
  peak: number
}

export const det = ([[a, b], [c, d]]: Mat) => a * d - b * c
const inv = (m: Mat): Mat => {
  const [[a, b], [c, d]] = m,
    t = det(m)
  return [
    [d / t, -b / t],
    [-c / t, a / t],
  ]
}
export const apply = ([x, y]: Vec, [[a, b], [c, d]]: Mat): Vec => [
  x * a + y * c,
  x * b + y * d,
]
export const mul = ([a, b]: Mat, m: Mat): Mat => [apply(a, m), apply(b, m)]
const dot = (a: Vec, b: Vec) => a[0] * b[0] + a[1] * b[1]
const minus = (a: Vec, b: Vec, n: number): Vec => [
  a[0] - n * b[0],
  a[1] - n * b[1],
]
function reduce(h: Mat, lattice: Mat) {
  let [p, q] = h
  for (let k = 0; k < 64; k++) {
    const [a, b] = mul([p, q], lattice)
    if (dot(a, a) > dot(b, b) + 1e-9) {
      ;[p, q] = [q, p]
      continue
    }
    const t = dot(a, b) / dot(a, a)
    if (Math.abs(t) <= 0.5 + 1e-9) {
      const matrix: Mat = det([p, q]) > 0 ? [p, q] : [p, [-q[0], -q[1]]]
      return { matrix, cell: mul(matrix, lattice) }
    }
    q = minus(q, p, Math.round(t))
  }
  throw Error('Nonconvergent lattice reduction')
}
function cells(layer: Layer, max: number) {
  const all = []
  for (let a = 1; a <= max; a++)
    for (let d = 1; a * d <= max; d++)
      for (let b = 0; b < d; b++) {
        const item = reduce(
          [
            [a, b],
            [0, d],
          ],
          layer.lattice,
        )
        all.push({ ...item, area: det(item.cell), count: a * d })
      }
  return all
}
// Include equivalent short bases near the square and hexagonal boundaries.
const variants: Mat[] = []
for (let i = -1; i <= 1; i++)
  for (let j = -1; j <= 1; j++)
    for (let k = -1; k <= 1; k++)
      for (let l = -1; l <= 1; l++) {
        if (i * l - j * k === 1)
          variants.push([
            [i, j],
            [k, l],
          ])
      }

export function match(bottom: Layer, top: Layer, max: number, limit: number) {
  if (
    !Number.isInteger(max) ||
    max < 1 ||
    max > 16 ||
    limit < 0 ||
    limit > 0.15
  )
    throw Error('Invalid search bounds')
  const A = cells(bottom, max),
    B = cells(top, max)
  const best = new Map<string, Match>()
  for (const a of A)
    for (const b of B) {
      const ratio = a.area / b.area
      if (ratio < (1 - limit) ** 2 - 1e-10 || ratio > (1 + limit) ** 2 + 1e-10)
        continue
      const atoms = bottom.sites.length * a.count + top.sites.length * b.count
      for (const t of variants) {
        const f = mul(inv(mul(t, b.cell)), a.cell)
        const [[x, y], [z, w]] = f
        // Singular values via stable sum and difference of 2x2 norms.
        const sum = Math.hypot(x + w, y - z),
          diff = Math.hypot(x - w, y + z)
        const strains: Vec = [(sum + diff) / 2 - 1, (sum - diff) / 2 - 1]
        const peak = Math.max(...strains.map(Math.abs))
        if (peak > limit + 1e-10) continue
        const twist = (Math.atan2(y - z, x + w) * 180) / Math.PI
        const key = a.count + '/' + b.count,
          prior = best.get(key)
        if (
          prior &&
          (peak > prior.peak + 1e-9 ||
            (Math.abs(peak - prior.peak) < 1e-9 &&
              Math.abs(twist) >= Math.abs(prior.twist)))
        )
          continue
        best.set(key, {
          bottom: a.matrix,
          top: mul(t, b.matrix),
          cell: a.cell,
          area: a.area,
          strains,
          twist,
          atoms,
          peak,
        })
      }
    }
  return [...best.values()].sort((a, b) => a.atoms - b.atoms || a.peak - b.peak)
}

function tile(layer: Layer, m: Mat, lift: number, shift: Vec) {
  const [[a, b], [c, d]] = m,
    mi = inv(m)
  const sites: Site[] = []
  // Quotient representatives of Z² modulo the supercell's row lattice.
  const translations: Vec[] = []
  for (let x = Math.min(0, a, c, a + c); x <= Math.max(0, a, c, a + c); x++)
    for (let y = Math.min(0, b, d, b + d); y <= Math.max(0, b, d, b + d); y++) {
      const uv = apply([x, y], mi)
      if (uv.every((s) => s >= -1e-9 && s < 1 - 1e-9)) translations.push(uv)
    }
  if (translations.length !== det(m))
    throw Error('Supercell multiplicity mismatch')
  const wrap = (v: number) => v - Math.floor(v)
  for (const [el, x, y, z] of layer.sites) {
    const [u, v] = apply([x, y], mi)
    for (const [i, j] of translations)
      sites.push([el, wrap(u + i + shift[0]), wrap(v + j + shift[1]), z + lift])
  }
  return sites
}
export function build(
  bottom: Layer,
  top: Layer,
  m: Match,
  spacing: number,
  shift: Vec = [0, 0],
) {
  if (!Number.isFinite(spacing) || spacing < 2 || spacing > 10)
    throw Error('Invalid separation')
  const thickness = (layer: Layer) => Math.max(...layer.sites.map((s) => s[3]))
  const height = 18 + thickness(bottom) + thickness(top) + spacing
  const sites = [
    ...tile(bottom, m.bottom, 9, [0, 0]),
    ...tile(top, m.top, 9 + thickness(bottom) + spacing, shift),
  ]
  const elements = Array.from(new Set(sites.map((s) => s[0]))).sort()
  const groups = elements.map((e) => sites.filter((s) => s[0] === e))
  const poscar =
    [
      bottom.id + ' + ' + top.id + ' SPECTRA unrelaxed',
      '1.0',
      ...m.cell.map((v) => v.join(' ') + ' 0'),
      '0 0 ' + height,
      elements.join(' '),
      groups.map((g) => g.length).join(' '),
      'Direct',
      ...groups
        .flat()
        .map(([, u, v, z]) =>
          [u, v, z / height].map((t) => t.toFixed(10)).join(' '),
        ),
    ].join('\n') + '\n'
  return { sites, height, poscar }
}
