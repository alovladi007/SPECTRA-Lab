import { counts, type Archive, type BinaryRow } from './materialModel'

export type Triple = [number, number, number]
export type TernarySystem = {
  example: string
  rows: BinaryRow[]
  facets: Triple[]
}
export type TernaryAtlas = {
  schema: 'spectra.ternary.v1'
  source: Archive & {
    authors: string
    license: string
    license_url: string
    changes: string
    database_sha256: string
  }
  columns: string[]
  systems: Record<string, TernarySystem>
}
export const fractionTolerance = 1e-10
export const energyTolerance = 1e-9
export const method =
  'Closed-system lower convex envelope of Alexandria PBE formation energies at 0 K. Each reduced composition uses its lowest-energy entry, with native ID breaking ties. Fractions count atoms. Triangular facets use zero-based row indices. Thermal, configurational and kinetic effects are omitted. Coplanar phases can admit equivalent mixtures.'

export function stoichiometry(elements: string[], formula: string): Triple {
  const c = counts(formula)
  if (
    elements.length !== 3 ||
    Object.keys(c).some((s) => !elements.includes(s))
  )
    throw Error('Composition outside the ternary system')
  return [c[elements[0]] || 0, c[elements[1]] || 0, c[elements[2]] || 0]
}

export function normalize(amounts: Triple): Triple {
  if (amounts.length !== 3 || amounts.some((x) => !Number.isFinite(x) || x < 0))
    throw Error('Enter three nonnegative atom amounts.')
  const total = amounts.reduce((s, x) => s + x, 0)
  if (!(total > 0) || !Number.isFinite(total))
    throw Error('Enter a finite, positive total number of atoms.')
  return [amounts[0] / total, amounts[1] / total, amounts[2] / total]
}

// Twice the signed area in independent coordinates (x_B, x_C).
function area(a: Triple, b: Triple, c: Triple) {
  return (b[1] - a[1]) * (c[2] - a[2]) - (c[1] - a[1]) * (b[2] - a[2])
}

export function surface(system: string, data: TernarySystem) {
  const elements = system.split('-')
  const points = data.rows.map(([key, id, formation, reported, n]) => {
    const atoms = stoichiometry(elements, key)
    if (!Number.isFinite(formation) || !Number.isSafeInteger(n) || n < 1)
      throw Error('Invalid ternary minimum')
    return { key, id, formation, reported, n, atoms, x: normalize(atoms) }
  })
  const vertices = new Set(data.facets.flat())
  const faces = data.facets.map((indices) => {
    if (indices.length !== 3 || indices.some((i) => !points[i]))
      throw Error('Invalid ternary facet')
    const [a, b, c] = indices.map((i) => points[i].x)
    const det = area(a, b, c)
    if (Math.abs(det) < 1e-12) throw Error('Degenerate ternary facet')
    return { indices, a, b, c, det }
  })
  if (
    elements.some((_, i) => !points.some((p) => p.x[i] === 1)) ||
    Math.abs(faces.reduce((s, face) => s + Math.abs(face.det), 0) - 1) >
      fractionTolerance
  )
    throw Error('Incomplete ternary surface')
  return { elements, faces, points, vertices }
}

export type Surface = ReturnType<typeof surface>

export function decompose(hull: Surface, amounts: Triple) {
  const x = normalize(amounts)
  // For a convex lower envelope the energy at x equals the maximum of
  // all supporting planes evaluated at x. Verify the interpolated answer
  // against that independent bound, including on shared edges.
  let bound = -Infinity
  const candidates = []
  for (const { indices, a, b, c, det } of hull.faces) {
    const w = [area(x, b, c) / det, area(a, x, c) / det, area(a, b, x) / det]
    const plane = indices.reduce(
      (s, j, k) => s + w[k] * hull.points[j].formation,
      0,
    )
    bound = Math.max(bound, plane)
    if (w.some((v) => v < -fractionTolerance || v > 1 + fractionTolerance))
      continue
    const clipped = w.map((v) => (Math.abs(v) < 1e-13 ? 0 : Math.max(0, v)))
    const total = clipped.reduce((s, v) => s + v, 0)
    const phases = indices
      .map((j, k) => ({ ...hull.points[j], weight: clipped[k] / total }))
      .filter((p) => p.weight > 0)
    const energy = phases.reduce((s, p) => s + p.weight * p.formation, 0)
    const reconstructed = x.map((_, i) =>
      phases.reduce((s, p) => s + p.weight * p.x[i], 0),
    )
    const massError = Math.max(
      Math.abs(phases.reduce((s, p) => s + p.weight, 0) - 1),
      ...x.map((v, i) => Math.abs(reconstructed[i] - v)),
    )
    if (massError <= fractionTolerance)
      candidates.push({ phases, energy, massError, reconstructed, indices })
  }
  const valid = candidates
    .filter((c) => Math.abs(c.energy - bound) <= energyTolerance)
    .sort((a, b) => a.massError - b.massError)
  if (!valid.length) throw Error('No balanced lower facet at this composition.')
  return {
    ...valid[0],
    x,
    bound,
    boundError: Math.abs(valid[0].energy - bound),
  }
}

export function minima(hull: Surface) {
  return hull.points.map((point, i) => {
    const { energy } = decompose(hull, point.atoms)
    const delta = point.formation - energy
    const vertex = hull.vertices.has(i)
    if (delta < -energyTolerance || (vertex && delta > energyTolerance))
      throw Error('Inconsistent ternary lower envelope')
    return {
      ...point,
      vertex,
      above: Math.abs(delta) <= energyTolerance ? 0 : delta,
    }
  })
}
