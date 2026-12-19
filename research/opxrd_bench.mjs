// The source label is used only for post-search scoring and omission tests.
import fs from 'node:fs'
import { createHash } from 'node:crypto'
import { gunzipSync, gzipSync } from 'node:zlib'
import { solve } from '../apps/web/src/app/dashboard/research/powderModel.ts'
const source = process.argv[2]
const path = 'services/analysis/app/research/atlas/'
const hash = (x) => createHash('sha256').update(x).digest('hex')
const library = JSON.parse(fs.readFileSync(path + 'powder.json'))
const samples = gunzipSync(fs.readFileSync(source + '/measured.ndjson.gz'))
  .toString()
  .trim()
  .split('\n')
  .map((x) => JSON.parse(x))
const formulas = new Map()
for (const f of library.reference) {
  const a = Array.from(f[0].matchAll(/([A-Z][a-z]?)(\d*)/g))
  if (
    a.map((k) => k[0]).join('') !== f[0] ||
    new Set(a.map((k) => k[1])).size !== a.length
  )
    continue
  const gcd = (a, b) => (b ? gcd(b, a % b) : a)
  const divisor = a.map((x) => Number(x[2] || 1)).reduce(gcd)
  formulas.set(
    f[0],
    a
      .map((z) => z[1] + Number(z[2] || 1) / divisor)
      .sort()
      .join(''),
  )
}
const known = new Set(formulas.values())
const cells = new Map(
  fs
    .readdirSync(source + '/recomputed')
    .filter((f) => f.endsWith('.json'))
    .sort()
    .map((file) => {
      const cell = JSON.parse(fs.readFileSync(source + '/recomputed/' + file))
      return [cell.source, cell]
    }),
)
const refs = [],
  keys = new Map()
for (const s of samples) {
  const result = cells.get(s.source)
  if (!result) throw Error('Missing source ' + s.source)
  if (result.points) {
    refs.push([s.source, 1, result.points])
    keys.set(s.source, s.key)
  }
}
const cohort = () => ({
  n: 0,
  exact: 0,
  top1: 0,
  top5: 0,
  above: 0,
  wrongAbove: 0,
  mean: 0,
  second: 0,
  misses: 0,
})
const summary = {
  repeat: cohort(),
  within: cohort(),
  unseen: cohort(),
  external: cohort(),
  outside: cohort(),
}
const rows = []
function trial(s, index, mode, lookup) {
  const status = summary[mode]
  const y = Array(1701).fill(0)
  y.splice(s.start, s.values.length, ...s.values)
  const window = [s.start, s.start + s.values.length - 1]
  let results
  try {
    results = solve({ reference: index }, y, 0.1, 6, window)
  } catch (e) {
    if (!/No resolved|No overlapping/.test(e.message)) throw e
    status.misses++
    return
  }
  const { hits, gain } = results,
    hit = hits[0],
    winner = index[hit.index][0]
  const targets = hits.map((h) => lookup.get(index[h.index][0]))
  const correct = s.key === targets[0]
  status.n++
  status.exact += Number(winner === s.source)
  status.top1 += Number(correct)
  status.top5 += Number(targets.slice(0, 5).includes(s.key))
  status.above += Number(hit.score >= 0.8)
  status.wrongAbove += Number(hit.score >= 0.8 && !correct)
  status.mean += hit.score
  status.second += Number(gain >= 0.04)
  rows.push({
    source: s.source,
    formula: s.key,
    mode,
    winner,
    winnerKey: lookup.get(winner),
    correct,
    angle: hit.shift * 0.05,
    score: hit.score,
    runner: hits.find((_, k) => targets[k] !== targets[0])?.score ?? null,
    reference_repeated:
      mode === 'repeat' &&
      refs.some(
        ([id, _, peaks]) =>
          id !== s.source &&
          keys.get(id) === s.key &&
          JSON.stringify(peaks) === JSON.stringify(cells.get(s.source)?.points),
      ),
    gain,
    length: s.values.length,
  })
  return { winner, score: hit.score, correct }
}
const examples = []
for (const [i, s] of samples.entries()) {
  const represented = known.has(s.key)
  const external = trial(
    s,
    library.reference,
    represented ? 'external' : 'outside',
    formulas,
  )
  if (keys.has(s.source)) {
    trial(s, refs, 'within', keys)
    if (refs.some(([id]) => id !== s.source && keys.get(id) === s.key)) {
      trial(
        s,
        refs.filter(([id]) => id !== s.source),
        'repeat',
        keys,
      )
    }
    trial(
      s,
      refs.filter((r) => keys.get(r[0]) !== s.key),
      'unseen',
      keys,
    )
  }
  // Keep the first cases in archive order, regardless of result.
  if (
    external &&
    ((represented && examples.filter((x) => x.represented).length < 6) ||
      (!represented && examples.filter((x) => !x.represented).length < 2))
  ) {
    examples.push({ ...s, ...external, represented })
  }
  if ((i + 1) % 100 === 0) console.log(i + 1, samples.length)
}
for (const c of Object.values(summary)) c.mean = c.n ? c.mean / c.n : null
// One maximum absent-reference score per composition. Group by element
// system, so neighboring stoichiometries never leak across this partition.
const split = (x) => parseInt(hash(x.replace(/[0-9]/g, '')).slice(0, 8), 16) % 2
const calibrate = (missing, matched) => {
  const pool = rows.filter((r) => r.mode === missing)
  const buckets = new Map()
  for (const row of pool)
    buckets.set(row.formula, Math.max(buckets.get(row.formula) ?? 0, row.score))
  const scores = [...buckets]
    .filter(([key]) => !split(key))
    .map(([, v]) => v)
    .sort((a, b) => a - b)
  const test = [...buckets].filter(([key]) => split(key)).map(([, v]) => v)
  const rank = Math.ceil((scores.length + 1) * 0.95)
  const threshold = scores[rank - 1]
  if (!Number.isFinite(threshold)) throw Error('Few calibration groups')
  const check = rows.filter((r) => r.mode === matched && split(r.formula))
  const measure = (cut) => ({
    falseAlarms: test.filter((x) => x > cut).length,
    held: test.length,
    positives: check.length,
    accepted: check.filter((r) => r.score > cut).length,
    correct: check.filter((r) => r.score > cut && r.correct).length,
  })
  return {
    n: scores.length,
    rank,
    threshold,
    baseline: measure(0.8),
    test: measure(threshold),
  }
}
const calibration = {
  opxrd: calibrate('unseen', 'within'),
  xbandgap: calibrate('outside', 'external'),
}
console.log(calibration)
const perSample = gzipSync(rows.map((x) => JSON.stringify(x)).join('\n') + '\n')
fs.writeFileSync('research/opxrd_results.ndjson.gz', perSample)
const audit = {
  counts: JSON.parse(fs.readFileSync(source + '/measured_counts.json')),
  summary,
  formulas: new Set(samples.map((x) => x.key)).size,
  recomputed: refs.length,
  calibration,
  index: refs.map(([id, _, peaks]) => [id, keys.get(id), peaks]),
  source_sha256:
    '38b62bcddf976debb3e41d2597d3f14ac6c1f1c8a33565a84a98ef38ba3b6044',
  examples,
  results_sha256: hash(perSample),
  powder_sha256: hash(fs.readFileSync(path + 'powder.json')),
  doi: '10.5281/zenodo.15298026',
}
fs.writeFileSync(path + 'measured.json', JSON.stringify(audit) + '\n')
console.log(summary)
