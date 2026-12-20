// Verify the published study without modifying the atlas or its original cache.
// Run from the repository root. New computations checkpoint each 128 seeds.
import { strict as assert } from 'node:assert'
import { createHash } from 'node:crypto'
import {
  existsSync,
  mkdirSync,
  readFileSync,
  renameSync,
  writeFileSync,
} from 'node:fs'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { design, fit } from '../../apps/web/src/app/dashboard/research/wafer.ts'
import {
  auditError,
  trial,
  firstSeed,
  budgets,
  plans,
  radius,
  scenarios,
} from '../../apps/web/src/app/dashboard/research/waferStudy.ts'

const [cache, work] = process.argv.slice(2)
if (!cache || !work)
  throw Error('Provide original trial directory and separate replay directory')
const load = (path) => JSON.parse(readFileSync(path, 'utf8'))
const digest = (value) => createHash('sha256').update(value).digest('hex')
const hash = (path) => digest(readFileSync(path))
const atlas = 'services/analysis/app/research/atlas/overlay_study.json'
const ui = 'apps/web/src/app/dashboard/research/'
assert.equal(hash(atlas), load('research/release.json').artifacts[atlas])
const { rows, ...signature } = load(atlas)
const n = 4096
const first = trial(firstSeed, 0)
assert.deepEqual(signature, {
  n,
  firstSeed,
  sites: first.rows.length,
  audit: first.audit.length,
  engine: hash(ui + 'wafer.ts'),
  generator: hash(ui + 'waferStudy.ts'),
  analysis: hash('research/overlay_study.mjs'),
})
const replay = hash(fileURLToPath(import.meta.url))
const chunk = 128
mkdirSync(work, { recursive: true })
function part(order, robust, scenario, start, selections) {
  const tag = [order, Number(robust), scenario, start].join('-')
  const path = join(work, 'seeds-' + tag + '.json')
  const identity = { signature, replay, order, robust, scenario, start, chunk }
  if (!existsSync(path)) {
    const values = []
    for (let k = start; k < start + chunk; k++) {
      const { rows: marks, audit } = trial(firstSeed + k, scenario)
      for (const indices of selections) {
        const { coeff } = fit(
          indices.map((i) => marks[i]),
          radius,
          order,
          robust,
        )
        const { rms, peak } = auditError(audit, coeff)
        assert(Number.isFinite(rms + peak))
        values.push(rms, peak)
      }
    }
    const sha256 = digest(JSON.stringify({ identity, values }))
    const temp = path + '.' + process.pid + '.tmp'
    writeFileSync(temp, JSON.stringify({ identity, values, sha256 }))
    renameSync(temp, path)
    console.log('Saved', tag, 'through', start + chunk)
  }
  const saved = load(path)
  assert.deepEqual(saved.identity, identity)
  assert.equal(saved.values.length, 2 * selections.length * chunk)
  assert(saved.values.every(Number.isFinite))
  assert.equal(
    digest(JSON.stringify({ identity, values: saved.values })),
    saved.sha256,
  )
  return saved.values
}
const avg = (values) => values.reduce((a, b) => a + b, 0) / n
const quantile = (values) =>
  [...values].sort((a, b) => a - b)[Math.ceil(0.95 * n) - 1]
function reproduce(order, robust, scenario) {
  const selections = budgets.flatMap((b) =>
    plans.map((p) => design(first.rows, radius, order, b, p)),
  )
  const errors = selections.map(() => ({ rms: [], peak: [] }))
  for (let start = 0; start < n; start += chunk) {
    const v = part(order, robust, scenario, start, selections)
    for (let j = 0; j < v.length; j += 2) {
      const series = errors[(j / 2) % selections.length]
      series.rms.push(v[j])
      series.peak.push(v[j + 1])
    }
  }
  return errors.map(({ rms, peak }, j) => {
    const p = j % plans.length
    const reference = errors[j - p].rms
    const differences = rms.map((x, i) => x - reference[i])
    const delta = avg(differences)
    const worst = Math.max(...rms)
    return {
      order,
      robust,
      scenario,
      plan: plans[p],
      budget: budgets[(j - p) / plans.length],
      rms: avg(rms),
      p95: quantile(rms),
      peak95: quantile(peak),
      worst,
      worstSeed: firstSeed + rms.indexOf(worst),
      delta,
      ties: differences.filter((x) => x === 0).length,
      beat: differences.filter((x) => x < 0).length,
      mcSE: Math.sqrt(avg(differences.map((x) => (x - delta) ** 2)) / (n - 1)),
    }
  })
}
let matched = 0,
  fromTrials = 0
for (const order of [1, 2, 3])
  for (const robust of [false, true])
    for (const scenario of scenarios.keys()) {
      const path = join(
        cache,
        ['trial', order, Number(robust), scenario].join('-') + '.json',
      )
      let batch
      if (existsSync(path)) {
        const saved = load(path)
        assert.deepEqual(saved.signature, signature)
        batch = saved.batch
        fromTrials += batch.length
      } else batch = reproduce(order, robust, scenario)
      assert.equal(batch.length, plans.length * budgets.length)
      assert.deepEqual(batch, rows.slice(matched, matched + batch.length))
      matched += batch.length
      console.log('Matched', matched, 'of', rows.length)
    }
assert.equal(matched, rows.length)
console.log({
  matched,
  fromTrials,
  fromSeedBlocks: matched - fromTrials,
  replicates: n,
})
