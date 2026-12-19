import fs from 'node:fs'
import { createHash } from 'node:crypto'
import {
  original,
  measure,
  roughness,
  curvature,
  trimmed,
} from '../apps/web/src/app/dashboard/research/semModel.ts'
const folder = 'services/analysis/app/research/atlas/'
const b = fs.readFileSync(folder + 'sem.json')
const data = JSON.parse(b)
const results = []
for (const f of data.images) {
  const scan = original(f),
    scale = 1000 / (f.bar.at(-1) - f.bar[0])
  for (const cut of [0.35, 0.5, 0.65]) {
    const m = measure(scan, cut)
    for (const block of [1, 2, 4, 8]) {
      const s = roughness(m, block)
      const result = {
        dose: f.dose,
        cut,
        block,
        lines: m.lines.length,
        cd: m.width * scale,
        pitch: m.pitch * scale,
        cdNominal: (m.width * 400) / m.pitch,
        reported: data.curve.find(([d]) => d === f.dose)[1],
        ...(s
          ? {
              n: s.tracked.length,
              total: s.total,
              edge: s.rawEdge3s * scale,
              width: s.width3s * scale,
              pooledFraction: s.pooledFraction,
              common: s.commonRms * scale,
              null95: s.null95 === null ? null : s.null95 * scale,
              tail: s.upperTail,
              removed: s.removed3s * scale,
            }
          : { n: 0 }),
      }
      if (s) {
        const model = curvature(s)
        result.fraction = model.fraction
        result.withheld = model.withheld
        result.bowNm = model.pooled * scale
        result.trims = [0, 16, 40, 80, 128].map((trim) => {
          const run = trim === 0 ? s : roughness(trimmed(m, trim), block)
          if (!run) return null
          const q = curvature(run)
          return {
            trim,
            fraction: q.fraction,
            withheld: q.withheld,
            bowNm: q.pooled * scale,
            tail: run.upperTail,
          }
        })
      }
      results.push(result)
      if (cut === 0.5 && block === 4) console.log(result)
    }
  }
}
fs.writeFileSync(
  folder + 'sem_audit.json',
  JSON.stringify(
    { sha256: createHash('sha256').update(b).digest('hex'), rows: results },
    null,
    2,
  ) + '\n',
)
