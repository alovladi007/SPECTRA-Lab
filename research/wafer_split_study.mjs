// Each independent wafer pair contributes exactly one value per endpoint.
// The five rotations of the audit set use the same measurements.
import assert from 'node:assert/strict'
import { pathToFileURL } from 'node:url'
import { budgets, pair, seed } from './wafer_confirmation.mjs'
import {
  plans,
  scenarios,
} from '../apps/web/src/app/dashboard/research/waferStudy.ts'

export const splits = [413, 701391, 2026, 317, 8197]
export const first = 5000
export const firstSeed = seed + 2 * first
const mean = (v) => v.reduce((s, x) => s + x, 0) / v.length
const best = (values) => values.indexOf(Math.min(...values))

// Choose the common strategy using only measured reference errors.
export function choose(reference) {
  const individual = reference.map(best)
  const common = best(plans.map((_, j) => mean(reference.map((row) => row[j]))))
  return { individual, common }
}

export function score(rotations) {
  assert.equal(rotations.length, splits.length)
  const { individual, common } = choose(
    rotations.map((r) => r.map((x) => x.reference)),
  )
  const later = choose(rotations.map((r) => r.map((x) => x.refit)))
  const avg = (fn) =>
    mean(rotations.map((r, i) => fn(r[common], r[individual[i]], r[0], i)))
  const reference = avg((a) => a.reference)
  const refit = avg((a) => a.refit)
  return {
    strategy: plans[common],
    reference,
    refit,
    single: avg((_, b) => b.refit),
    information: avg((_, __, base) => base.refit),
    vsSingle: avg((a, b) => a.refit - b.refit),
    vsInformation: avg((a, _, base) => a.refit - base.refit),
    truthVsSingle: avg((a, b) => a.truth - b.truth),
    repeat: Number(common === later.common),
    agreement: avg((_, __, ___, i) => Number(common === individual[i])),
    allAgree: Number(new Set(individual).size === 1),
  }
}

export function run(scenario, n) {
  assert(Number.isInteger(scenario) && scenarios[scenario])
  assert(Number.isInteger(n) && n >= 2 && n <= 1024)
  const samples = budgets.map(() => [])
  for (let i = 0; i < n; i++) {
    const instances = splits.map((s) => pair(first + i, scenario, s))
    for (const [k] of budgets.entries()) {
      samples[k].push(score(instances.map((v) => v[k].slice(0, plans.length))))
    }
  }
  return samples.map((rows, i) => {
    const result = {
      scenario: scenarios[scenario],
      budget: budgets[i],
      pairs: n,
    }
    for (const key of Object.keys(rows[0])) {
      if (key === 'strategy') continue
      const values = rows.map((r) => r[key])
      assert(values.every(Number.isFinite))
      const mu = mean(values)
      result[key] = mu
      result[key + '_se'] = Math.sqrt(
        mean(values.map((x) => (x - mu) ** 2)) / (n - 1),
      )
    }
    for (const strategy of plans)
      result['wins_' + strategy] = rows.filter(
        (r) => r.strategy === strategy,
      ).length
    return result
  })
}

if (
  process.argv[1] &&
  import.meta.url === pathToFileURL(process.argv[1]).href
) {
  const result = run(Number(process.argv[2]), Number(process.argv[3] ?? 1024))
  const keys = Object.keys(result[0])
  console.log(keys.join(','))
  for (const r of result)
    console.log(
      keys
        .map((k) =>
          typeof r[k] === 'number' && !Number.isInteger(r[k])
            ? r[k].toFixed(9)
            : r[k],
        )
        .join(','),
    )
}
