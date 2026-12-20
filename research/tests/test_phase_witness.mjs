// Run from the repository root. Optionally pass a downloaded JSON file for replay.
import { readFileSync } from 'node:fs'
import { createHash } from 'node:crypto'
import { bounds, witnessStudy, witnessPacket } from '../../apps/web/src/app/dashboard/research/phaseWitness.mjs'

const read = name => readFileSync('services/analysis/app/research/atlas/' + name + '.json')
const raw = read('phase_triage')
const data = JSON.parse(raw), atlas = JSON.parse(read('phase_risk'))
const series = await witnessStudy(data)
const packet = (w, s) => witnessPacket(data, atlas.credit, series, w, s)
function check(ok, message) {
  if (!ok) throw Error(message)
}
check(createHash('sha256').update(raw).digest('hex') === packet(25, 10).modelSHA256, 'Model digest')
function close(a, b) {
  check(Math.abs(a - b) < 1e-11, 'Numeric mismatch: ' + a + ' vs ' + b)
}
function compare(a, b) {
  if (typeof a === 'number' && typeof b === 'number') return close(a, b)
  if (a && b && typeof a === 'object' && typeof b === 'object') {
    check(Array.isArray(a) === Array.isArray(b), 'Container type')
    check(JSON.stringify(Object.keys(a).sort()) === JSON.stringify(Object.keys(b).sort()), 'Fields')
    for (const k of Object.keys(a)) compare(a[k], b[k])
  } else check(a === b, 'Value mismatch')
}
function replay(input) {
  compare(input, packet(input.window, input.scale))
}
for (const item of series) {
  for (const m of item.mixtures) replay(JSON.parse(JSON.stringify(packet(item.window, m.scale))))
}
for (const edit of [
  p => { p.series[0].interval[1] += 0.1 },
  p => { p.series[1].mixtures[1].mean = null },
  p => { p.window = 75 },
  p => { p.credit = '' },
  p => { p.inputs.agree = 'changed' },
]) {
  const copy = JSON.parse(JSON.stringify(packet(25, 10)))
  edit(copy)
  let failed = false
  try { replay(copy) } catch { failed = true }
  check(failed, 'Edited export accepted')
}

// Independent complete-family check against the published multi-window examples.
const overlap = data.ranking.filter(r => atlas.examples[r.key])
check(overlap.length === 9, 'Example overlap')
for (const r of overlap) {
  const family = atlas.examples[r.key]
  check(family[0][0] === r.id, 'Anchor identity')
  for (const {window} of series) {
    const inside = row => row[2] <= family[0][2] + window / 1000 + 1e-12
    const rows = family.filter(inside)
    const bad = rows.filter(([, , , g, d, h]) =>
      g < 0.5 || g > 3 || d < g || d - g > 0.0500000001 || h < 0 || h > 0.05)
    check(Boolean(bad.length) === Boolean(r.observed && inside(r.witness)), 'Conflict label')
    if (bad.length) check(bad[0][0] === r.witness[0], 'First failure')
    if (window === 50) check(rows.length === r.n && rows.length - bad.length === r.hits, 'Counts')
  }
}

// Recompute via the linear difference of squared losses and normalized row weights.
const eligible = JSON.parse(read('phase_transfer'))
for (const [i, cell] of series.entries()) {
  // These comparisons are empirical properties of this release. Missing data in
  // wider windows could otherwise make narrower cohorts non-nested.
  const full = eligible.cells.find(c => c.window === cell.window).all
  check(full.model.n >= cell.confirmed && full.model.n <= cell.confirmed + cell.uncertain,
    'Index membership outside witness bounds')
  check(full.model.positive === cell.conflicts, 'Index conflict count')
  check(full.gain[0] >= cell.bounds[0] - 1e-11 && full.gain[0] <= cell.bounds[1] + 1e-11,
    'Index gain outside witness bounds')
  let gain = 0, conflicts = 0, pairs = 0
  const totals = [0, 0, 0, 0]
  for (const r of data.ranking) {
    const d = r.witness[2] - r.anchor[0]
    const y = Number(r.n > r.hits && d <= cell.window / 1000 + 1e-12)
    conflicts += y
    gain += (r.prior - r.score) * (r.prior + r.score - 2 * y)
    if (r.n !== 2) continue
    pairs++
    for (const [j, s] of [Infinity, 0.01, 0.025, 0.05].entries()) {
      const weight = Math.exp(-d / s)
      totals[j] += y * weight / (1 + weight)
    }
  }
  check(conflicts === [263, 414, 706, 944][i] && conflicts === cell.conflicts, 'Window')
  check(pairs === 1296 && cell.pairCount === pairs, 'Pair count')
  close(gain / data.ranking.length, cell.gain)
  totals.forEach((v, j) => close(v / pairs, cell.mixtures[j].mean))
}
for (let n = 0; n <= 10; n++) {
  const fixed = [-0.11, 0.2], possible = Array.from({length:n}, (_, i) => Math.sin(i))
  const values = []
  for (let mask = 0; mask < 2 ** n; mask++) {
    const rows = fixed.concat(possible.filter((_, i) => mask & (1 << i)))
    values.push(rows.reduce((a, b) => a + b) / rows.length)
  }
  compare(bounds(fixed, possible), [Math.min(...values), Math.max(...values)])
}
if (process.argv[2]) replay(JSON.parse(readFileSync(process.argv[2])))
console.log('Verified four windows, nine full families, exhaustive bounds and 16 exports')
