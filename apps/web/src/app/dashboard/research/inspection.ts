import type { Study } from './Yield'

export type Method = 'linear' | 'trees' | 'missing'
export type Cadence = 'window' | 'week' | 'day'
export type Policy = {
  cadence: Cadence
  span: number
  delay: number
  anchors: string[]
  rows: number[]
}
export interface Feedback {
  source: string
  code: string
  model_code: string
  sklearn: string
  numpy: string
  fits: number
  methods: Method[]
  profiles: Policy[]
  runs: [string, string, string, number, number, number[][]][]
}

export function buildCalendar(data: Study) {
  const labels = new Map<number, number>()
  for (const f of data.folds)
    for (const [id, y] of f.ranked.linear) labels.set(id, y)
  return { labels, folds: data.folds }
}

export function replay(
  calendar: ReturnType<typeof buildCalendar>,
  feedback: Feedback,
  policy: Policy,
  method: Method,
  capacity: number,
) {
  if (!Number.isInteger(capacity) || capacity < 0 || capacity > 100)
    throw Error('Invalid inspection capacity')
  const col = feedback.methods.indexOf(method)
  if (col < 0) throw Error('Unknown ranking method')
  let reviewed = 0,
    hits = 0,
    failures = 0,
    total = 0,
    before = 0,
    lastWindow = -1
  const days = policy.rows.map((key, i) => {
    const [date, first, last, training, trainFails, orders] = feedback.runs[key]
    const anchor = policy.anchors[i]
    const window = calendar.folds.findIndex(
      (f) => date >= f.start && date <= f.end,
    )
    if (window < 0 || anchor > date || last >= anchor)
      throw Error('Invalid training or review date')
    if (window !== lastWindow) {
      before = 0
      lastWindow = window
    }
    const ranked = orders[col]
    const n = ranked.length
    const slots =
      Math.floor(((before + n) * capacity) / 100) -
      Math.floor((before * capacity) / 100)
    before += n
    const queue = ranked.slice(0, slots)
    const failed = ranked.filter((id) => calendar.labels.get(id) === 1)
    const caught = queue.filter((id) => calendar.labels.get(id) === 1)
    total += n
    reviewed += slots
    hits += caught.length
    failures += failed.length
    return {
      date,
      window,
      anchor,
      first,
      last,
      training,
      trainFails,
      n,
      slots,
      queue,
      failed,
      caught,
    }
  })
  return {
    cadence: policy.cadence,
    span: policy.span,
    delay: policy.delay,
    method,
    capacity,
    total,
    reviewed,
    hits,
    failures,
    days,
  }
}

// Exact daily random-review reference, conditional on fixed dates, slots and
// failure labels. Convolve counts for independent draws without replacement.
export function randomReview(
  days: { n: number; slots: number; failed: number[] }[],
) {
  function choose(n: number, k: number) {
    if (k < 0 || k > n) return 0
    let c = 1
    for (let i = 1; i <= Math.min(k, n - k); i++) c = (c * (n + 1 - i)) / i
    return c
  }
  let pmf = [1],
    expected = 0
  for (const { n, slots, failed } of days) {
    const bad = failed.length
    expected += (slots * bad) / n
    if (!bad || !slots) continue
    const next = Array(pmf.length + Math.min(slots, bad)).fill(0) as number[]
    for (
      let k = Math.max(0, slots - (n - bad));
      k <= Math.min(slots, bad);
      k++
    ) {
      const p = (choose(bad, k) * choose(n - bad, slots - k)) / choose(n, slots)
      pmf.forEach((v, j) => {
        next[j + k] += p * v
      })
    }
    pmf = next
  }
  const quantile = (q: number) => {
    let sum = 0
    return pmf.findIndex((p) => (sum += p) >= q)
  }
  return { expected, low: quantile(0.025), high: quantile(0.975), pmf }
}
