import type { SitePlan, Vector } from './wafer'

export const planNames: Record<SitePlan, string> = {
  information: 'D-optimal',
  coverage: 'Space filling',
  alternating: 'Alternating',
}

type Panel = { strategy: SitePlan; selection: number[]; predicted: Vector[] }

// Different designs leave different marks out. Score them on the intersection
// of their holdouts, never on a mark used by any fit in the comparison.
export function commonHoldout(panels: Panel[]) {
  const n = panels[0].predicted.length
  const picked = new Set<number>()
  for (const panel of panels) {
    if (
      panel.predicted.length !== n ||
      panel.selection.length !== panels[0].selection.length
    )
      throw Error('Mismatched wafer or sampling budget')
    for (const i of panel.selection) picked.add(i)
  }
  const indices = Array.from({ length: n }, (_, i) => i).filter(
    (i) => !picked.has(i),
  )
  const scores = panels.map(({ strategy, selection, predicted }) => {
    const distances = indices
      .map((i) => Math.hypot(predicted[i].dx, predicted[i].dy))
      .sort((a, b) => a - b)
    const rms = distances.length
      ? Math.sqrt(distances.reduce((s, d) => s + d * d, 0) / distances.length)
      : null
    const p95 = distances[Math.ceil(0.95 * distances.length) - 1] ?? null
    return { strategy, selection, rms, p95 }
  })
  return { indices, scores }
}

// Grid values need not improve monotonically with mark count. Keep the first
// crossing separate from the first crossing that holds at every larger budget.
export function targetBudgets(
  rows: import('./waferStudy').Summary[],
  metric: 'rms' | 'p95' | 'peak95',
  target: number,
  fields: number[],
  budgets: number[],
) {
  if (
    !Number.isFinite(target) ||
    target <= 0 ||
    !fields.length ||
    !budgets.length ||
    new Set(fields).size !== fields.length ||
    budgets.some(
      (n, i) =>
        !Number.isInteger(n) || n <= 0 || (i > 0 && n <= budgets[i - 1]),
    )
  )
    throw Error('Invalid wafer target or study grid')
  const settings = new Set(
    rows.map((r) => [r.order, r.robust, r.plan].join('/')),
  )
  if (settings.size !== 1) throw Error('Use one plan, order and estimator')
  const series = budgets.map((budget) => {
    const observations = fields.map((scenario) => {
      const matches = rows.filter(
        (r) => r.budget === budget && r.scenario === scenario,
      )
      if (
        matches.length !== 1 ||
        !Number.isFinite(matches[0][metric]) ||
        matches[0][metric] < 0
      )
        throw Error('Incomplete or ambiguous simulation grid')
      return { scenario, value: matches[0][metric] }
    })
    const worst = observations.reduce((a, b) => (a.value >= b.value ? a : b))
    return {
      budget,
      limitingScenario: worst.scenario,
      error: worst.value,
      meets: worst.value <= target,
    }
  })
  const first = series.find((r) => r.meets)?.budget ?? null
  const sustained =
    series.find((_, i) => series.slice(i).every((r) => r.meets))?.budget ?? null
  return { plan: rows[0].plan, first, sustained, series }
}
