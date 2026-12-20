// Independent pairs of simulated wafers. Hold the spatial split and model fixed.
// Run one scenario at a time to keep memory bounded and allow independent reruns.
import { strict as assert } from 'node:assert'
import { pathToFileURL } from 'node:url'
import * as engine from '../apps/web/src/app/dashboard/research/wafer.ts'
import {
  plans,
  trial,
  auditError,
  scenarios,
} from '../apps/web/src/app/dashboard/research/waferStudy.ts'
import {
  fixedAudit,
  lockAudit,
  confirmWafers,
} from '../apps/web/src/app/dashboard/research/waferAudit.ts'

export const budgets = [20, 36, 60]
export const seed = 920000
const split = 413
const names = [...plans, 'reference_winner']
const mean = (v) => v.reduce((s, x) => s + x, 0) / v.length
const se = (v) => {
  const m = mean(v)
  return Math.sqrt(
    v.reduce((s, x) => s + (x - m) ** 2, 0) / (v.length * (v.length - 1)),
  )
}
const minIndex = (values) =>
  values.reduce((best, r, i) => (r < values[best] ? i : best), 0)
export function pair(index, scenario, splitSeed = split) {
  const reference = trial(seed + 2 * index, scenario)
  const later = trial(seed + 2 * index + 1, scenario)
  const report = fixedAudit(
    reference.rows,
    150,
    3,
    true,
    splitSeed,
    plans,
    budgets,
    engine,
  )
  assert.equal(report.audit.length, 42)
  return budgets.map((budget) => {
    const outcomes = plans.map((strategy) => {
      const protocol = lockAudit(reference.rows, report, strategy, budget, 1)
      const before = report.results.find(
        (r) => r.strategy === strategy && r.budget === budget,
      )
      const [result] = confirmWafers(protocol, [later.rows], engine).results
      return {
        strategy,
        reference: before.rms,
        frozen: result.transfer.rms,
        refit: result.refit.rms,
        delta: result.change,
        truth: auditError(later.audit, result.coeff).rms,
        met: Number(result.meets),
      }
    })
    // The winner is chosen without looking at the later wafer or noiseless grid.
    const winner = minIndex(outcomes.map((x) => x.reference))
    const bestLater = minIndex(outcomes.map((x) => x.refit))
    return [...outcomes, outcomes[winner]].map((r, j) => ({
      ...r,
      budget,
      method: names[j],
      repeat: Number(winner === bestLater),
      relative: r.refit - outcomes[0].refit,
      relativeTruth: r.truth - outcomes[0].truth,
      gap: r.refit - r.reference,
    }))
  })
}

export function study(scenario, n) {
  if (
    !Number.isInteger(scenario) ||
    !scenarios[scenario] ||
    !Number.isInteger(n) ||
    n < 2 ||
    n > 4096
  )
    throw Error('Expected scenario 0–3 and 2–4096 pairs')
  const rows = Array.from({ length: n }, (_, i) => pair(i, scenario).flat())
  return rows[0].map(({ budget, method }, i) => {
    const values = (k) => rows.map((r) => r[i][k])
    const summary = { scenario: scenarios[scenario], budget, method, pairs: n }
    for (const key of [
      'reference',
      'frozen',
      'refit',
      'truth',
      'delta',
      'relative',
      'relativeTruth',
      'gap',
      'met',
    ]) {
      const v = values(key)
      assert(v.every(Number.isFinite))
      summary[key] = mean(v)
      summary[key + '_se'] = se(v)
    }
    if (method === 'reference_winner') {
      summary.repeat = mean(values('repeat'))
      for (const name of plans)
        summary[name] = values('strategy').filter((s) => s === name).length
      assert.equal(
        plans.reduce((s, p) => s + summary[p], 0),
        n,
      )
    }
    return summary
  })
}

if (
  process.argv[1] &&
  import.meta.url === pathToFileURL(process.argv[1]).href
) {
  const rows = study(Number(process.argv[2]), Number(process.argv[3] ?? 4096))
  const fields = Object.keys(rows.at(-1))
  console.log(fields.join(','))
  for (const row of rows)
    console.log(
      fields
        .map((k) =>
          typeof row[k] === 'number' && !Number.isInteger(row[k])
            ? row[k].toFixed(9)
            : (row[k] ?? ''),
        )
        .join(','),
    )
}
