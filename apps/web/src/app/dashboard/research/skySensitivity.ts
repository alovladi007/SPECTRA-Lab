import type { LayoutTest } from './skyModel'
export interface Guard {
  draws: number
  seed: number
  base: string
  script: string
  records: Record<
    string,
    [
      votes: number,
      amplitude: number | null,
      cross: number,
      ratio: number,
      delayed: number,
      drainChange: number | null,
    ]
  >
}
export function replayGuard(
  study: LayoutTest,
  guard: Guard,
  consensus: number,
  limit: number | null,
) {
  if (
    consensus < 0 ||
    consensus > 100 ||
    !Number.isFinite(consensus) ||
    (limit !== null && (!Number.isFinite(limit) || limit <= 0))
  )
    throw new Error('Invalid guard settings')
  const records = study.records.map((row) => {
    const [votes, amplitude, cross, ratio, delayed, drainChange] =
      guard.records[row.specimen]
    // The decision uses only the prior sweep. When enabled, rescaling uses
    // the other bias's gate and body currents but no new drain measurement.
    const passes = (row.calibration ?? 0) > 0
    const accept = passes && votes * 100 >= consensus * guard.draws
    const scale =
      limit === null || !amplitude ? 1 : Math.min(1, limit / amplitude)
    const gain = scale * (cross - scale * ratio)
    return {
      specimen: row.specimen,
      family: row.family,
      layout: row.layout,
      otherLayouts: row.other_layouts,
      passes,
      accept,
      votes,
      original: row.gain,
      amplitude,
      scale,
      gain,
      delayedGain: scale * (delayed - scale * ratio),
      drainChange,
    }
  })
  const kept = records.filter((r) => r.accept)
  const values = kept.map((r) => r.gain).sort((a, b) => a - b)
  const midpoint = Math.floor(values.length / 2)
  const improved = kept.filter((r) => r.gain > 0).length
  return {
    consensus,
    limit,
    records,
    kept: kept.length,
    skippedHelpful: records.filter((r) => !r.accept && r.original > 0).length,
    improved,
    severe: kept.filter((r) => r.gain <= -1).length,
    stillSevere: kept.filter((r) => r.original <= -1 && r.gain <= -1).length,
    newlyHelpful: kept.filter((r) => r.original <= 0 && r.gain > 0).length,
    scaled: kept.filter((r) => r.scale < 1).length,
    median: kept.length
      ? (values[midpoint] + values[values.length - 1 - midpoint]) / 2
      : null,
    worst: kept.length ? 1 - values[0] : null,
  }
}
