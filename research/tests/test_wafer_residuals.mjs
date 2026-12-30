import assert from 'node:assert/strict'
import * as engine from '../../apps/web/src/app/dashboard/research/wafer.ts'
import {
  fixedAudit,
  lockAudit,
  confirmWafers,
} from '../../apps/web/src/app/dashboard/research/waferAudit.ts'
import { siteResiduals } from '../../apps/web/src/app/dashboard/research/waferResiduals.ts'
import { plans } from '../../apps/web/src/app/dashboard/research/waferStudy.ts'

const close = (a, b) => assert(Math.abs(a - b) < 1e-9, a + ' vs ' + b)
const base = engine.benchmark().map(({ x, y }) => ({ x, y, dx: 0, dy: 0 }))
const w = (dx, dy) => base.map((r) => ({ ...r, dx, dy }))
const ref = fixedAudit(base, 150, 3, true, 317, plans, [36], engine)
const p = lockAudit(base, ref, 'coverage', 36, 1)
const run = (...wafers) => confirmWafers(p, wafers, engine)
assert.equal(siteResiduals(run(w(1, 1))), null)
const batch = run(w(2, 4), w(4, 4).reverse())
const report = siteResiduals(batch)
assert.equal(report.wafers, 2)
assert.equal(report.marks, 42)
close(report.transfer.meanVectorRms, 5)
close(report.transfer.totalRms, Math.sqrt(26))
close(report.transfer.variationRms, 1)
close(report.refit.totalRms, 0)
for (const row of report.transfer.sites) {
  close(row.meanX, 3)
  close(row.meanY, 4)
}
const one = p.reserved[0]
const shifted = (dy) =>
  w(3, -1).map((r) =>
    r.x === one.x && r.y === one.y ? { ...r, dy: r.dy + dy } : r,
  )
const distinct = siteResiduals(run(shifted(1), shifted(-1)))
close(distinct.refit.sites[0].variationRms, 1)
close(distinct.refit.meanVectorRms, 0)
close(distinct.refit.variationRms, Math.sqrt(1 / 42))
const other = run(
  ...Array.from({ length: 32 }, (_, i) => engine.benchmark(i + 600)),
)
const summary = siteResiduals(other)
for (const mode of ['transfer', 'refit']) {
  const r = summary[mode]
  close(r.totalRms ** 2, r.meanVectorRms ** 2 + r.variationRms ** 2)
  close(
    r.totalRms ** 2,
    other.results.reduce((s, w) => s + w[mode].rms ** 2, 0) / 32,
  )
  for (const mark of r.sites)
    close(mark.totalRms ** 2, mark.meanMagnitude ** 2 + mark.variationRms ** 2)
}
batch.results[1].refit.residuals.reverse()
assert.throws(() => siteResiduals(batch), /alignment/)
console.log(
  'Verified one, two and 32-wafer residual summaries, signed translations, localized variation and alignment',
)
