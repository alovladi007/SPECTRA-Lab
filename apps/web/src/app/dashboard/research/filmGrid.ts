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

export type RepeatCounts = [number, number, number][]
export type Confirmation = {
  grid: string
  process: string
  script: string
  model: string
  n: number
  seeds: number[]
  spectra: number
  cases: [number, number, number, number, RepeatCounts, RepeatCounts][]
}
export function driftRanking(
  ranking: ReturnType<typeof gridRanking>,
  study: ProcessStudy,
  threshold: number,
) {
  if (
    !Number.isInteger(threshold) ||
    threshold < 0 ||
    threshold >= study.limits.length
  )
    throw Error('Unknown band limit.')
  return ranking
    .map((r, i) => {
      const source = study.designs[r.design]
      if (source.films.join(',') !== r.films.join(','))
        throw Error('Different film orders.')
      const counts = source.rows[r.index].map((row) => row[threshold + 5])
      return {
        ...r,
        gridRank: i + 1,
        counts,
        minimum: Math.min(...counts) / study.n,
      }
    })
    .sort((a, b) => b.minimum - a.minimum || a.gridRank - b.gridRank)
}
export function recheck(
  ordered: ReturnType<typeof driftRanking>,
  confirmation: Confirmation,
  threshold: number,
) {
  const target = ordered[0],
    base = ordered.find((r) => r.gridRank === 1)!
  if (base.design === target.design) return null
  const row = confirmation.cases.find(
    (r) => r[0] === target.index && r[1] === threshold,
  )
  if (
    !row ||
    row[2] !== base.design ||
    row[3] !== target.design ||
    confirmation.n <= 0
  )
    throw Error('Changed comparison.')
  const n = confirmation.n
  function summarize(hits: RepeatCounts) {
    if (
      !hits.length ||
      hits.length !== confirmation.seeds.length ||
      hits.some(
        (r) =>
          r.length !== 3 ||
          r.some((x) => !Number.isInteger(x) || x < 0 || x > n),
      )
    )
      throw Error('Unexpected confirmation counts.')
    const byMode = [0, 1, 2].map(
      (i) => hits.reduce((s, r) => s + r[i], 0) / (n * hits.length),
    )
    return { byMode, minimum: Math.min(...byMode), hits }
  }
  const original = summarize(row[4]),
    alternative = summarize(row[5])
  const changes = row[5].map(
    (r, i) => (Math.min(...r) - Math.min(...row[4][i])) / n,
  )
  return {
    base,
    target,
    original,
    alternative,
    changes,
    positive: changes.filter((x) => x > 0).length,
    ties: changes.filter((x) => x === 0).length,
    gain: alternative.minimum - original.minimum,
  }
}
