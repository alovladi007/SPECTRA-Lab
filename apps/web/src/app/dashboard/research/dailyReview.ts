export const methods = {
  trees: 'Extra trees',
  linear: 'Logistic regression',
  missing: 'Missing values alone',
}
export type Method = keyof typeof methods
export interface Fold {
  train: number
  train_fail: number
  train_end: string
  start: string
  end: string
  n: number
  fail: number
  ranked: Record<Method, number[][]>
  metrics: Record<
    Method,
    { ap: number; auc: number; ap_minus_prevalence_ci: [number, number] }
  >
}
export interface Study {
  rows: number
  observed: number
  sensors: number
  fail: number
  folds: Fold[]
  source: string[]
}
export type DayRanks = { date: string; ids: number[]; hist: number[][][] }
export interface Stability {
  study: string
  source: string
  model_code: string
  refit_code: string
  seed: number
  sklearn: string
  numpy: string
  methods: Method[]
  draws: number
  ranks_sha256: string
  hit_range: [number, number, number][][]
  windows: DayRanks[][]
}
type Inspected = {
  id: number
  rank: number
  score: number
  failed: boolean
  inspect: boolean
  frequency: number
}
type ReviewDay = {
  date: string
  window: number
  capacity: number
  rows: Inspected[]
  failures: number
  found: number
  expected: number
}
const sum = (x: number[]) => x.reduce((a, b) => a + b, 0)

function choose(n: number, k: number) {
  if (k < 0 || k > n) return 0
  let value = 1
  for (let i = 1; i <= Math.min(k, n - k); i++)
    value = (value * (n + 1 - i)) / i
  return value
}
// Under uniform independent sampling within days, the number of failures
// caught on each date is hypergeometric. Convolve the exact discrete laws.
export function randomReference(
  days: { size: number; failures: number; capacity: number }[],
) {
  let distribution = [1]
  for (const { size, failures, capacity } of days) {
    if (
      ![size, failures, capacity].every(Number.isInteger) ||
      size < 1 ||
      failures < 0 ||
      capacity < 0 ||
      failures > size ||
      capacity > size
    )
      throw new Error('Invalid daily counts')
    const next = Array(distribution.length + Math.min(failures, capacity)).fill(
      0,
    ) as number[]
    for (
      let j = Math.max(0, capacity - size + failures);
      j <= Math.min(failures, capacity);
      j++
    ) {
      const mass =
        (choose(failures, j) * choose(size - failures, capacity - j)) /
        choose(size, capacity)
      for (let i = 0; i < distribution.length; i++)
        next[i + j] += mass * distribution[i]
    }
    distribution = next
  }
  const total = sum(distribution)
  distribution = distribution.map((v) => v / total)
  function quantile(q: number) {
    let cumul = 0
    return distribution.findIndex((v) => (cumul += v) >= q)
  }
  return {
    distribution,
    low: quantile(0.025),
    high: quantile(0.975),
    expected: sum(distribution.map((x, i) => x * i)),
  }
}

export function dailyReview(
  data: Study,
  ranks: Stability,
  method: Method,
  budget: number,
) {
  if (
    !Number.isInteger(budget) ||
    budget < 0 ||
    budget > 100 ||
    data.source[1] !== ranks.source ||
    ranks.windows.length !== data.folds.length
  )
    throw new Error('Inconsistent yield inputs')
  const key = ranks.methods.indexOf(method)
  if (key < 0) throw new Error('Unknown estimator')
  const days: ReviewDay[] = data.folds.flatMap((fold, window) => {
    const original = new Map(
      fold.ranked[method].map(([id, y, score]) => [
        id,
        { failed: y === 1, score },
      ]),
    )
    let seen = 0,
      used = 0
    return ranks.windows[window].map(({ date, ids, hist }) => {
      seen += ids.length
      const capacity = Math.floor((seen * budget) / 100) - used
      used += capacity
      const candidates = ids.map((id, i) => {
        const row = original.get(id)
        if (!row) throw new Error('Unknown source row')
        return {
          id,
          ...row,
          frequency: sum(hist[key][i].slice(0, capacity)) / ranks.draws,
        }
      })
      candidates.sort((a, b) => b.score - a.score || a.id - b.id)
      const rows = candidates.map((v, i) => ({
        ...v,
        rank: i + 1,
        inspect: i < capacity,
      }))
      const failures = rows.filter((r) => r.failed).length,
        found = rows.filter((r) => r.failed && r.inspect).length
      return {
        date,
        window,
        capacity,
        rows,
        found,
        failures,
        expected: (failures * capacity) / rows.length,
      }
    })
  })
  const reviews = sum(days.map((d) => d.capacity))
  const found = sum(days.map((d) => d.found)),
    failures = sum(days.map((d) => d.failures))
  const selected = days.flatMap((day) => day.rows.filter((r) => r.inspect))
  const reference = randomReference(
    days.map((d) => ({
      size: d.rows.length,
      capacity: d.capacity,
      failures: d.failures,
    })),
  )
  return {
    method,
    budget,
    days,
    reviews,
    found,
    failures,
    falseAlarms: reviews - found,
    reference,
    expectedOverlap: reviews
      ? sum(selected.map((r) => r.frequency)) / reviews
      : null,
    refitQuantiles: ranks.hit_range[key][budget],
    meanRefitHits: sum(
      days.flatMap((day) =>
        day.rows.filter((r) => r.failed).map((r) => r.frequency),
      ),
    ),
  }
}
