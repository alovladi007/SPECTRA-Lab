// Independent admittance calculation. Positive imaginary index corresponds to loss.
type C = [number, number]
const add = ([a, b]: C, [c, d]: C): C => [a + c, b + d]
const sub = ([a, b]: C, [c, d]: C): C => [a - c, b - d]
const mul = ([a, b]: C, [c, d]: C): C => [a * c - b * d, a * d + b * c]
const div = ([a, b]: C, [c, d]: C): C => [
  (a * c + b * d) / (c * c + d * d),
  (b * c - a * d) / (c * c + d * d),
]
const root = ([a, b]: C): C => [
  Math.sqrt(Math.max(0, (Math.hypot(a, b) + a) / 2)),
  Math.sqrt(Math.max(0, (Math.hypot(a, b) - a) / 2)),
]
const power = ([a, b]: C) => a * a + b * b
export interface Design {
  films: [string, string]
  nm: [number, number]
  normal: number
  worst: number
  dense: number
  check: number[]
  evaluations: number
  converged: boolean
}
export interface Optics {
  wavelength: number[]
  nk: Record<string, C[]>
  designs: Design[]
  bare: number
  revision: string
  sources: Record<string, { path: string; sha256: string }>
}

export function reflectance(
  data: Optics,
  films: string[],
  d: number[],
  angle: number,
) {
  const transverse = Math.sin((angle * Math.PI) / 180) ** 2
  const air: C = [1, 0]
  return data.wavelength.map((lambda, i) => {
    const media = [air, ...films.map((f) => data.nk[f][i]), data.nk.Si[i]]
    const kz = media.map((n) => root(sub(mul(n, n), [transverse, 0])))
    function solve(y: C[]) {
      let admittance = y[y.length - 1]
      for (let j = films.length; j > 0; j--) {
        const scale = (4 * Math.PI * d[j - 1]) / lambda
        const phase = kz[j][0] * scale,
          decay = Math.exp(-kz[j][1] * scale)
        const reflected = mul(
          div(sub(y[j], admittance), add(y[j], admittance)),
          [decay * Math.cos(phase), decay * Math.sin(phase)],
        )
        admittance = mul(y[j], div(sub(air, reflected), add(air, reflected)))
      }
      return power(div(sub(y[0], admittance), add(y[0], admittance)))
    }
    const s = solve(kz),
      p = solve(media.map((n, j) => div(mul(n, n), kz[j])))
    return (s + p) / 2
  })
}
export function spectra(
  data: Optics,
  films: string[],
  d: number[],
  angle: number,
  tolerance: number,
) {
  const lines = [-tolerance, 0, tolerance].flatMap((a) =>
    [-tolerance, 0, tolerance].map((b) =>
      reflectance(data, films, [d[0] + a, d[1] + b], angle),
    ),
  )
  const avg = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length
  return {
    line: lines[4],
    bare: reflectance(data, [], [], angle),
    mean: avg(lines[4]),
    worst: Math.max(...lines.map(avg)),
    low: data.wavelength.map((_, i) => Math.min(...lines.map((v) => v[i]))),
    high: data.wavelength.map((_, i) => Math.max(...lines.map((v) => v[i]))),
  }
}
