// One JSON line per locked design. A reader can verify each line without
// keeping the full set of reference coordinates and omissions in memory.
import { createHash } from 'node:crypto'
import { once } from 'node:events'
import * as engine from '../../apps/web/src/app/dashboard/research/wafer.ts'
import {
  auditSeeds,
  fixedAudit,
  lockAudit,
  serializePlan,
} from '../../apps/web/src/app/dashboard/research/waferAudit.ts'
import {
  plans,
  budgets,
} from '../../apps/web/src/app/dashboard/research/waferStudy.ts'
const rows = engine.benchmark(413)
for (const order of [1, 2, 3])
  for (const seed of auditSeeds) {
    const audit = fixedAudit(
      rows,
      150,
      order,
      false,
      seed,
      plans,
      budgets,
      engine,
    )
    for (const budget of budgets)
      for (const strategy of plans) {
        const p = lockAudit(rows, audit, strategy, budget, 1)
        const plan = serializePlan('Simulation · seed 413', rows, p)
        const planSha256 = createHash('sha256').update(plan).digest('hex')
        const report = {
          planSha256,
          ...engine.planGeometry(p.training, p.reserved, p.radius, p.order),
        }
        if (!process.stdout.write(JSON.stringify([plan, report]) + '\n'))
          await once(process.stdout, 'drain')
      }
  }
