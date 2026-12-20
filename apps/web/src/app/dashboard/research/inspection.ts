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
  const membership = new Map<number, number>()
  data.folds.forEach((fold, index) => {
    for (const [id, y] of fold.ranked.linear) {
      if (labels.has(id) || (y !== 0 && y !== 1))
        throw Error('Invalid review cohort')
      labels.set(id, y)
      membership.set(id, index)
    }
  })
  return { labels, membership, folds: data.folds, source: data.source[1] }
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
  if (feedback.source !== calendar.source) throw Error('SECOM source mismatch')
  const seen = new Set<number>()
  let previous = ''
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
    const cutoff = Date.parse(anchor) - policy.delay * 86400000
    if (
      window < 0 ||
      date <= previous ||
      anchor > date ||
      !Number.isFinite(cutoff) ||
      !(Date.parse(last) < cutoff) ||
      !(Date.parse(first) <= Date.parse(last)) ||
      (policy.span && Date.parse(first) < cutoff - policy.span * 86400000)
    )
      throw Error('Invalid training or review date')
    if (window !== lastWindow) {
      before = 0
      lastWindow = window
    }
    const ranked = orders[col]
    previous = date
    for (const id of ranked) {
      if (seen.has(id) || calendar.membership.get(id) !== window)
        throw Error('Invalid review cohort')
      seen.add(id)
    }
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
      ...hitRange(n, failed.length, slots),
      queue,
      failed,
      caught,
    }
  })
  if (total !== calendar.labels.size) throw Error('Incomplete review cohort')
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

// Leave one test window out of the tally only. The historical fits stay frozen.
export function pairedWindows(
  current: ReturnType<typeof replay>,
  reference: ReturnType<typeof replay>,
) {
  if (
    reference.delay !== 0 ||
    current.method !== reference.method ||
    current.capacity !== reference.capacity ||
    current.cadence !== reference.cadence ||
    current.span !== reference.span ||
    current.days.length !== reference.days.length
  )
    throw Error('Incompatible zero-delay control')
  const windows = new Map<
    number,
    {
      window: number
      start: string
      end: string
      reviews: number
      failures: number
      hits: number
      zeroDelayHits: number
      shared: number
      gained: number[]
      lost: number[]
    }
  >()
  for (const [i, d] of current.days.entries()) {
    const control = reference.days[i]
    if (
      d.date !== control.date ||
      d.window !== control.window ||
      d.slots !== control.slots ||
      d.n !== control.n ||
      d.failed.length !== control.failed.length ||
      d.failed.some((id) => !control.failed.includes(id))
    )
      throw Error('Unpaired inspection dates')
    const row = windows.get(d.window) ?? {
      window: d.window,
      start: d.date,
      end: d.date,
      reviews: 0,
      failures: 0,
      hits: 0,
      zeroDelayHits: 0,
      shared: 0,
      gained: [] as number[],
      lost: [] as number[],
    }
    row.end = d.date
    row.reviews += d.slots
    row.failures += d.failed.length
    row.hits += d.caught.length
    row.zeroDelayHits += control.caught.length
    row.shared += d.queue.filter((id) => control.queue.includes(id)).length
    row.gained.push(...d.caught.filter((id) => !control.caught.includes(id)))
    row.lost.push(...control.caught.filter((id) => !d.caught.includes(id)))
    windows.set(d.window, row)
  }
  return [...windows.values()].map((row) => ({
    ...row,
    delta: row.hits - row.zeroDelayHits,
    deltaWithoutWindow:
      current.hits - reference.hits - (row.hits - row.zeroDelayHits),
  }))
}

// Extremes over all rankings of this day's observed rows, with slots fixed.
// Each bound is attainable by ordering the labels, without assuming any model
// could know those labels at inspection time.
function hitRange(n: number, failures: number, slots: number) {
  return {
    minimumHits: Math.max(0, slots - (n - failures)),
    maximumHits: Math.min(slots, failures),
  }
}

// At a higher percentage the cumulative allowance cannot shrink, but a daily
// increment can. Hold rankings fixed and track exactly which reviews move.
export function capacitySteps(full: ReturnType<typeof replay>) {
  if (full.capacity !== 100 || full.days.some((d) => d.queue.length !== d.n))
    throw Error('Complete daily rankings required')
  const previous = full.days.map(() => 0)
  return Array.from({ length: 100 }, (_, j) => {
    const capacity = j + 1
    let reviewed = 0,
      hits = 0,
      expected = 0,
      added = 0,
      removed = 0,
      minimumHits = 0,
      maximumHits = 0,
      windowMaximum = 0,
      windowSlots = 0,
      windowFailures = 0
    const gained: { date: string; id: number }[] = [],
      lost: { date: string; id: number }[] = []
    let window = -1,
      before = 0
    full.days.forEach((day, i) => {
      if (window !== day.window) {
        windowMaximum += Math.min(windowSlots, windowFailures)
        windowSlots = windowFailures = 0
        before = 0
        window = day.window
      }
      const slots =
        Math.floor(((before + day.n) * capacity) / 100) -
        Math.floor((before * capacity) / 100)
      before += day.n
      reviewed += slots
      const range = hitRange(day.n, day.failed.length, slots)
      minimumHits += range.minimumHits
      maximumHits += range.maximumHits
      windowSlots += slots
      windowFailures += day.failed.length
      expected += (slots * day.failed.length) / day.n
      added += Math.max(0, slots - previous[i])
      removed += Math.max(0, previous[i] - slots)
      for (const id of day.failed) {
        const rank = day.queue.indexOf(id)
        if (rank < 0) throw Error('Missing failure in complete ranking')
        if (rank < slots) {
          hits++
          if (rank >= previous[i]) gained.push({ date: day.date, id })
        } else if (rank < previous[i]) lost.push({ date: day.date, id })
      }
      previous[i] = slots
    })
    windowMaximum += Math.min(windowSlots, windowFailures)
    return {
      capacity,
      reviewed,
      hits,
      minimumHits,
      maximumHits,
      windowMaximum,
      missedAtWindowLimit: full.failures - windowMaximum,
      missedFromDailyLimits: windowMaximum - maximumHits,
      missedWithinDailyQueues: maximumHits - hits,
      expected,
      added,
      removed,
      gained,
      lost,
      delta: gained.length - lost.length,
    }
  })
}
