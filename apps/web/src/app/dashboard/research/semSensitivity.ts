// Scenarios within an exposure reuse the same pixels. Pair each threshold and
// pooling length with its own untrimmed estimate before summarizing changes.
export type AuditRow = {
  dose: number
  cut: number
  block: number
  cd: number
  pitch: number
  cdNominal: number
  reported: number
  fraction: number
  withheld: number
  bowNm: number
  trims: ({ trim: number; withheld: number } | null)[]
}

export const trimSizes = [0, 16, 40, 80, 128]

export function cropSensitivity(rows: AuditRow[]) {
  const doses = [...new Set(rows.map((r) => r.dose))].sort((a, b) => a - b)
  return doses.map((dose) => {
    const group = rows.filter((r) => r.dose === dose)
    const names = new Set(group.map((r) => [r.cut, r.block].join('/')))
    if (
      names.size !== group.length ||
      group.some((r) => !Number.isFinite(r.withheld))
    )
      throw Error('Invalid full-field settings.')
    const values = group.map((r) => {
      const byTrim = new Map<number, number>()
      for (const item of r.trims) {
        if (!item) continue
        if (
          byTrim.has(item.trim) ||
          !trimSizes.includes(item.trim) ||
          !Number.isFinite(item.withheld)
        )
          throw Error('Invalid crop settings.')
        byTrim.set(item.trim, item.withheld)
      }
      if (byTrim.get(0) !== r.withheld)
        throw Error('Full-field result differs from the zero trim.')
      return byTrim
    })
    const counts = trimSizes.map((trim) => {
      const pairs = values.flatMap((map, i) => {
        const value = map.get(trim)
        return value === undefined ? [] : [{ value, full: group[i].withheld }]
      })
      const changes = pairs
        .map(({ value, full }) => value - full)
        .sort((a, b) => a - b)
      const mid = Math.floor(changes.length / 2)
      return {
        trim,
        n: pairs.length,
        positive: pairs.filter((p) => p.value > 0).length,
        gained: pairs.filter((p) => p.value > 0 && p.full <= 0).length,
        lost: pairs.filter((p) => p.value <= 0 && p.full > 0).length,
        medianChange: !changes.length
          ? null
          : changes.length % 2
            ? changes[mid]
            : (changes[mid - 1] + changes[mid]) / 2,
      }
    })
    const complete = values.filter((map) => map.size === trimSizes.length)
    const positiveAll = complete.filter((map) =>
      [...map.values()].every((x) => x > 0),
    ).length
    return { dose, counts, positiveAll, complete: complete.length }
  })
}
