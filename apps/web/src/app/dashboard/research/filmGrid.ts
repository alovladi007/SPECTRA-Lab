export type Optimum = [
  upper: number,
  lower: number,
  worst: number,
  angle: number,
  upperAtWorst: number,
  lowerAtWorst: number,
]
export interface FilmGrid {
  source: string
  kernel: string
  code: string
  subdivisions: number
  angle_caps: number[]
  budgets: number[]
  tolerances: number[]
  designs: { films: [string, string]; rows: Optimum[] }[]
}
export interface ProcessStudy {
  n: number
  source: string
  grid: string
  script: string
  seed: number
  modes: string[]
  limits: number[]
  designs: {
    films: [string, string]
    simulations: number
    rows: number[][][]
  }[]
}
export function gridRanking(
  grid: FilmGrid,
  cap: number,
  tolerance: number,
  budget: number,
) {
  const i = grid.angle_caps.indexOf(cap),
    j = grid.tolerances.indexOf(tolerance),
    k = grid.budgets.indexOf(budget)
  if (Math.min(i, j, k) < 0) throw new Error('Unknown design constraint')
  const index = (i * grid.tolerances.length + j) * grid.budgets.length + k
  return grid.designs
    .map(({ films, rows }, design) => {
      const [top, bottom, worst, angle, x, y] = rows[index]
      return {
        design,
        index,
        films,
        nm: [top, bottom] as [number, number],
        worst,
        angle,
        atWorst: [x, y] as [number, number],
      }
    })
    .sort((a, b) => a.worst - b.worst || a.design - b.design)
}
