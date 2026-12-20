import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { budgets, pair, seed, study } from '../wafer_confirmation.mjs'
import {
  plans,
  scenarios,
  trial,
} from '../../apps/web/src/app/dashboard/research/waferStudy.ts'
import { reserveSites } from '../../apps/web/src/app/dashboard/research/waferAudit.ts'
import { design, fit } from '../../apps/web/src/app/dashboard/research/wafer.ts'

const close = (x, y, eps = 2e-9) =>
  assert(Math.abs(x - y) <= eps, x + ' vs ' + y)
const rms = (rows, coeff) => {
  let sum = 0
  for (const { x, y, dx, dy } of rows) {
    const u = x / 150,
      v = y / 150
    const predict = (c) =>
      c[0] +
      u * (c[1] + u * (c[3] + u * c[6]) + v * (c[4] + u * c[7] + v * c[8])) +
      v * (c[2] + v * (c[5] + v * c[9]))
    sum += (predict(coeff.x) - dx) ** 2 + (predict(coeff.y) - dy) ** 2
  }
  return Math.sqrt(sum / rows.length)
}
const methods = [...plans, 'reference_winner']
for (const scenario of scenarios.keys()) {
  const small = study(scenario, 2)
  const direct = [0, 1].map((i) => {
    const a = trial(seed + 2 * i, scenario)
    const b = trial(seed + 2 * i + 1, scenario)
    const { audit, candidates } = reserveSites(a.rows, 413)
    assert.equal(audit.length, 42)
    assert.equal(candidates.length, 171)
    assert.equal(b.audit.length, 208)
    const rows = pair(i, scenario)
    for (const [j, n] of budgets.entries()) {
      const results = rows[j]
      for (const [k, strategy] of plans.entries()) {
        const selected = design(
          candidates.map((p) => a.rows[p]),
          150,
          3,
          n,
          strategy,
        )
        const refit = (wafer) =>
          fit(
            selected.map((p) => wafer.rows[candidates[p]]),
            150,
            3,
            true,
          ).coeff
        const reserved = (wafer) => audit.map(({ index }) => wafer.rows[index])
        const ref = refit(a),
          next = refit(b)
        const r = results[k]
        close(r.reference, rms(reserved(a), ref))
        close(r.frozen, rms(reserved(b), ref))
        close(r.refit, rms(reserved(b), next))
        close(r.truth, rms(b.audit, next))
        assert.equal(r.met, Number(r.refit <= 1))
      }
      const first = (key) =>
        results.slice(0, 3).sort((x, y) => x[key] - y[key])[0]
      const winner = results.at(-1)
      assert.deepEqual(winner, {
        ...first('reference'),
        method: 'reference_winner',
      })
      assert.equal(
        winner.repeat,
        Number(winner.strategy === first('refit').strategy),
      )
    }
    return rows.flat()
  })
  for (const [k, r] of small.entries()) {
    for (const field of Object.keys(r).filter((s) => s.endsWith('_se'))) {
      const name = field.slice(0, -3)
      const [a, b] = direct.map((v) => v[k][name])
      close(r[name], (a + b) / 2)
      close(r[field], Math.abs(a - b) / 2)
    }
  }
}
for (const args of [
  [-1, 2],
  [4, 2],
  [0, 1],
  [0, 4097],
  [0, 2.5],
])
  assert.throws(() => study(...args))

// Verify every archived summary without running the full simulation.
const [header, ...data] = readFileSync(
  new URL('../wafer_confirmation.csv', import.meta.url),
  'utf8',
)
  .trim()
  .split(/\r?\n/)
const keys = header.split(',')
assert.equal(data.length, scenarios.length * budgets.length * methods.length)
for (const scenario of scenarios)
  for (const budget of budgets) {
    const rows = methods.map((method) => {
      const fields = data.shift().split(',')
      assert.equal(fields.length, keys.length)
      const r = Object.fromEntries(
        keys.map((k, i) => [
          k,
          i < 3 ? fields[i] : fields[i] === '' ? null : Number(fields[i]),
        ]),
      )
      assert.deepEqual(
        [r.scenario, r.budget, r.method, r.pairs],
        [scenario, String(budget), method, 4096],
      )
      for (const k of keys.filter((s) => s.endsWith('_se'))) {
        assert(Number.isFinite(r[k]) && r[k] >= 0)
        assert(Number.isFinite(r[k.slice(0, -3)]))
      }
      close(r.delta, r.refit - r.frozen)
      close(r.gap, r.refit - r.reference)
      assert(r.met >= 0 && r.met <= 1 && r.truth >= 0)
      close(r.met, Math.round(r.pairs * r.met) / r.pairs)
      close(r.met_se, Math.sqrt((r.met * (1 - r.met)) / (r.pairs - 1)))
      return r
    })
    for (const r of rows) {
      close(r.relative, r.refit - rows[0].refit)
      close(r.relativeTruth, r.truth - rows[0].truth)
      assert(rows.at(-1).reference <= r.reference)
    }
    const chosen = rows.at(-1)
    assert.equal(
      plans.reduce((s, p) => s + chosen[p], 0),
      4096,
    )
    assert(plans.every((p) => Number.isInteger(chosen[p]) && chosen[p] >= 0))
    assert(chosen.repeat >= 0 && chosen.repeat <= 1)
    close(chosen.repeat, Math.round(4096 * chosen.repeat) / 4096)
  }
console.log(
  'Checked independent scoring for 8 pairs, two-pair errors and all 48 archived summaries',
)
