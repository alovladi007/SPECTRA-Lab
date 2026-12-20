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
