import type { confirmWafers } from './waferAudit'

type Batch = ReturnType<typeof confirmWafers>
type Mode = 'transfer' | 'refit'
const square = (x: number, y: number) => x * x + y * y

// Describe only the observed batch. The denominator is the wafer count, so
// total mean square = squared mean vector + centered mean square at each mark.
export function siteResiduals(batch: Batch) {
  const { reserved, training } = batch.protocol
  const n = batch.results.length
  if (n < 2) return null
  function summarize(mode: Mode) {
    const sites = reserved.map(({ x, y, sector }, j) => {
      const index = training.length + j
      const values = batch.results.map((wafer) => {
        const r = wafer[mode].residuals[j]
        const mark = wafer.rows[index]
        if (
          !r ||
          !mark ||
          r.index !== index ||
          r.sector !== sector ||
          mark.x !== x ||
          mark.y !== y ||
          !Number.isFinite(r.dx) ||
          !Number.isFinite(r.dy)
        )
          throw Error('Check reserved-site alignment across wafers.')
        return r
      })
      const meanX = values.reduce((s, r) => s + r.dx, 0) / n
      const meanY = values.reduce((s, r) => s + r.dy, 0) / n
      const total = values.reduce((s, r) => s + square(r.dx, r.dy), 0) / n
      const centered =
        values.reduce((s, r) => s + square(r.dx - meanX, r.dy - meanY), 0) / n
      return {
        index,
        x,
        y,
        sector,
        meanX,
        meanY,
        meanMagnitude: Math.hypot(meanX, meanY),
        totalRms: Math.sqrt(total),
        variationRms: Math.sqrt(centered),
      }
    })
    const pooled = (key: 'meanMagnitude' | 'totalRms' | 'variationRms') =>
      Math.sqrt(sites.reduce((s, r) => s + r[key] ** 2, 0) / sites.length)
    return {
      totalRms: pooled('totalRms'),
      meanVectorRms: pooled('meanMagnitude'),
      variationRms: pooled('variationRms'),
      sites,
    }
  }
  return {
    version: 1,
    wafers: n,
    marks: reserved.length,
    transfer: summarize('transfer'),
    refit: summarize('refit'),
  }
}
