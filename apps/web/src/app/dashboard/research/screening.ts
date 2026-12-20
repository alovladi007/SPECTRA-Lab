export interface ScreeningRecord {
  id: string
  system: string
  formula: string
  composition: string
  sg: number
  gap: number
  target: 0 | 1
  scores: number[]
  ordinal: number
}

export interface ScreeningData {
  methods: string[]
  test_sha256: Record<string, string>
  projection: string
  rows: ScreeningRecord[]
}

export function ranking(data: ScreeningData, column: number) {
  if (!Number.isInteger(column) || !data.methods[column] || !data.rows.length)
    throw new RangeError('Unknown ranking')
  const values = data.rows.map((r) => r.scores[column])
  if (!values.every(Number.isFinite))
    throw new RangeError('Non-finite prediction')
  // CSV position is the fixed tie-breaker used by the released experiments.
  const order = values
    .map((_, i) => i)
    .sort((a, b) => values[b] - values[a] || a - b)
  const rank = Array<number>(order.length)
  const hits = [0]
  const curve = [[0, 0]]
  order.forEach((i, j) => {
    rank[i] = j + 1
    const positive = data.rows[i].target
    hits.push(hits[j] + positive)
    if (positive) curve.push([j + 1, hits[j]], [j + 1, hits[j + 1]])
  })
  curve.push([order.length, hits[order.length]])
  return {
    method: data.methods[column],
    column,
    values,
    order,
    rank,
    hits,
    curve,
  }
}

export type Ranking = ReturnType<typeof ranking>

export function boundary(result: Ranking, budget: number) {
  const { order, values, hits } = result
  if (!Number.isInteger(budget) || budget < 1 || budget > order.length)
    throw new RangeError('Invalid screening budget')
  const score = values[order[budget - 1]]
  let start = budget - 1,
    end = budget
  while (start > 0 && values[order[start - 1]] === score) start--
  while (end < order.length && values[order[end]] === score) end++
  const group = end - start,
    positives = hits[end] - hits[start],
    slots = budget - start
  return {
    method: result.method,
    score,
    hits: hits[budget],
    precision: hits[budget] / budget,
    group,
    slots,
    positives,
    fewest: hits[start] + Math.max(0, slots - (group - positives)),
    most: hits[start] + Math.min(slots, positives),
    mean: hits[start] + (slots * positives) / group,
  }
}

export function pairedList(
  data: ScreeningData,
  a: Ranking,
  b: Ranking,
  budget: number,
) {
  const first = boundary(a, budget),
    second = boundary(b, budget)
  const list = data.rows.map((r, i) => {
    const rankA = a.rank[i],
      rankB = b.rank[i]
    const chosenA = rankA <= budget,
      chosenB = rankB <= budget
    const selection = chosenA
      ? chosenB
        ? 'Both'
        : 'A only'
      : chosenB
        ? 'B only'
        : 'Neither'
    return { ...r, position: i + 1, rankA, rankB, selection }
  })
  const shared = list.filter((r) => r.selection === 'Both')
  const sharedHits = shared.reduce((n, r) => n + r.target, 0)
  return {
    budget,
    first,
    second,
    overlap: shared.length,
    sharedHits,
    onlyAHits: first.hits - sharedHits,
    onlyBHits: second.hits - sharedHits,
    difference: first.hits - second.hits,
    list,
  }
}
