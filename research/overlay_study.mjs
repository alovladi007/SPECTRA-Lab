// Run from the repository root with Node 22.18+ and type stripping.
import { design, fit } from '../apps/web/src/app/dashboard/research/wafer.ts'
import {
  auditError,
  trial,
  firstSeed,
  budgets,
  plans,
  scenarios,
  radius,
} from '../apps/web/src/app/dashboard/research/waferStudy.ts'
import { createHash } from 'node:crypto'
import {
  mkdirSync,
  readFileSync,
  writeFileSync,
  existsSync,
  renameSync,
} from 'node:fs'
import { join } from 'node:path'
const [cache, total, action] = process.argv.slice(2)
const n = Number(total)
if (!cache || !Number.isSafeInteger(n) || n < 2 || n > 16384)
  throw Error('Supply a cache directory and a replicate count from 2 to 16384')
mkdirSync(cache, { recursive: true })
const digest = (file) =>
  createHash('sha256').update(readFileSync(file)).digest('hex')
const src = 'apps/web/src/app/dashboard/research/'
const first = trial(firstSeed, 0)
const signature = {
  n,
  firstSeed,
  sites: first.rows.length,
  audit: first.audit.length,
  engine: digest(src + 'wafer.ts'),
  generator: digest(src + 'waferStudy.ts'),
  analysis: digest('research/overlay_study.mjs'),
}
const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length
const q95 = (xs) => [...xs].sort((a, b) => a - b)[Math.ceil(0.95 * n) - 1]
function summarize(values, base) {
  const rms = values.map((v) => v.rms),
    d = rms.map((x, i) => x - base[i].rms)
  const delta = mean(d),
    worst = Math.max(...rms)
  return {
    rms: mean(rms),
    p95: q95(rms),
    peak95: q95(values.map((v) => v.peak)),
    beat: d.filter((x) => x < 0).length,
    ties: d.filter((x) => x === 0).length,
    delta,
    mcSE: Math.sqrt(mean(d.map((x) => (x - delta) ** 2)) / (n - 1)),
    worstSeed: firstSeed + rms.indexOf(worst),
    worst,
  }
}
const start = Date.now(),
  rows = []
for (const order of [1, 2, 3]) {
  const selections = plans.map((p) =>
    design(first.rows, radius, order, Math.max(...budgets), p),
  )
  for (const robust of [false, true])
    for (let scenario = 0; scenario < scenarios.length; scenario++) {
      const path = join(
        cache,
        'trial-' + order + '-' + Number(robust) + '-' + scenario + '.json',
      )
      if (!existsSync(path)) {
        if (action === 'publish') throw Error('Missing checkpoint ' + path)
        const results = budgets.map(() => plans.map(() => []))
        for (let j = 0; j < n; j++) {
          const sample = trial(firstSeed + j, scenario)
          for (let b = 0; b < budgets.length; b++)
            for (let p = 0; p < plans.length; p++) {
              const observations = selections[p]
                .slice(0, budgets[b])
                .map((i) => sample.rows[i])
              const { coeff } = fit(observations, radius, order, robust)
              const error = auditError(sample.audit, coeff)
              if (!Number.isFinite(error.rms + error.peak))
                throw Error('Invalid result')
              results[b][p].push(error)
            }
        }
        const batch = budgets.flatMap((budget, b) =>
          plans.map((plan, p) => ({
            scenario,
            budget,
            order,
            robust,
            plan,
            ...summarize(results[b][p], results[b][0]),
          })),
        )
        writeFileSync(path + '.tmp', JSON.stringify({ signature, batch }))
        renameSync(path + '.tmp', path)
      }
      const saved = JSON.parse(readFileSync(path))
      if (
        JSON.stringify(saved.signature) !== JSON.stringify(signature) ||
        saved.batch.length !== plans.length * budgets.length
      )
        throw Error('Changed simulation')
      rows.push(...saved.batch)
      console.log(
        rows.length,
        order,
        robust,
        scenario,
        (Date.now() - start) / 1000,
      )
    }
}
if (action === 'publish')
  writeFileSync(
    'services/analysis/app/research/atlas/overlay_study.json',
    JSON.stringify({ ...signature, rows }) + '\n',
  )
