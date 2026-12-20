import { transferTrace } from '../../apps/web/src/app/dashboard/research/skyModel.ts'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { createHash } from 'node:crypto'
import { spawn } from 'node:child_process'
import { createInterface } from 'node:readline'
import {
  skyPair,
  inspectBlock,
  parseMdm,
} from '../../apps/web/src/app/dashboard/research/skyModel.ts'
const base = new URL(
  '../../services/analysis/app/research/atlas/',
  import.meta.url,
)
const study = JSON.parse(readFileSync(new URL('sky_transfer.json', base)))
const sky = JSON.parse(readFileSync(new URL('sky.json', base)))
const proc = spawn('python3', [
  '-c',
  `import zipfile,sys,json
with zipfile.ZipFile(sys.argv[1]) as f:
 for name in sorted(n for n in f.namelist() if 'IDVD' in n):
  print(json.dumps([name,f.read(name).decode(),f.read(name.replace('IDVD','IDVG')).decode()]))
`,
  new URL('sky130.zip', base).pathname,
])
let index = 0,
  points = 0,
  crossings = 0
const near = (a, b) =>
  assert.ok(Math.abs(a - b) < 1e-7 * Math.max(1, Math.abs(a)), a + ' vs ' + b)
const code = new Promise((r) => proc.on('exit', r))
for await (const row of createInterface({ input: proc.stdout })) {
  const [path, d, g] = JSON.parse(row)
  const expected = sky.pairs[index++]
  assert.equal(path, expected.path)
  assert.deepEqual(
    [d, g].map((x) => createHash('sha256').update(x).digest('hex')),
    expected.hashes,
  )
  const record = skyPair([d, g])
  const reference = study.records.find((x) => Number(x.specimen) === index - 1)
  if (reference)
    near(transferTrace(record.output, reference).gain, reference.gain)
  assert.equal(record.points, expected.points)
  assert.equal(record.intersections.length, expected.crossings)
  points += record.points
  crossings += record.intersections.length
  const b = record.output.find((v) => v.body === 0 && v.held === 0)
  const f = inspectBlock(b)
  f.peaks.forEach((x, i) => {
    assert.equal(x.k, expected.modes.k[i])
    near(x.share, expected.modes.share[i])
    near(f.rms[i], expected.modes.rms[i])
  })
  if (expected.gain !== null) near(f.prediction.gain, expected.gain)
  else assert.equal(f.prediction, null)
}
assert.equal(await code, 0)
assert.equal(index, 518)
assert.equal(points, sky.counts.points)
assert.equal(
  crossings,
  sky.bands.reduce((s, v) => s + v.n, 0),
)
const [d, g] = sky.examples[0].files
assert.throws(() => skyPair([g, d]))
assert.throws(() => parseMdm(d.slice(0, -20), 'VD'))
assert.throws(() => parseMdm(d.replace('ICCAP_VAR', 'VARIABLE'), 'VD'))
assert.throws(() =>
  parseMdm(d.replace(/#VD[^\n]+\n\s+\S+/, '#VD ID IB IG\n NaN'), 'VD'),
)
assert.throws(() => skyPair([d + d.slice(d.indexOf('BEGIN_DB')), g]))
console.log(
  'SKY130 parity for all',
  index,
  'file pairs,',
  points,
  'bias points and',
  crossings,
  'exact matches',
)

import { replayGuard } from '../../apps/web/src/app/dashboard/research/skySensitivity.ts'
const guard = JSON.parse(readFileSync(new URL('sky_guard.json', base)))
const before = replayGuard(study, guard, 0, null)
const strict = replayGuard(study, guard, 100, null)
const capped = replayGuard(study, guard, 100, 1)
assert.equal(before.kept, study.diagnostic.passes.n)
assert.equal(before.improved, study.diagnostic.passes.improved)
assert.equal(before.severe, 4)
assert.equal(strict.severe, 4)
assert.equal(strict.kept, 331)
assert.equal(capped.severe, 3)
assert.throws(() => replayGuard(study, guard, 101, 1))
assert.throws(() => replayGuard(study, guard, 80, -1))
for (const row of study.records) {
  const r = before.records.find((v) => v.specimen === row.specimen)
  assert(Math.abs(r.gain - row.gain) < 1e-8)
  assert(Math.abs(r.delayedGain - row.roll) < 1e-8)
}
for (const r of capped.records) {
  assert(r.scale * r.amplitude <= 1 + 1e-10)
  assert(r.scale > 0 && r.scale <= 1)
  if (r.drainChange > 0)
    assert(1 - r.gain <= (1 + 1 / r.drainChange) ** 2 + 1e-10)
}
console.log(
  'Zero-body agreement and amplitude cap',
  before.severe,
  strict.severe,
  capped.severe,
)

// A small reversal can lie within the absolute spacing tolerance. Its sign
// must still invalidate the sweep even when no bias tuple is repeated.
const profile = (v) =>
  [
    'BEGIN_HEADER',
    'END_HEADER',
    'BEGIN_DB',
    'ICCAP_VAR VG 0',
    'ICCAP_VAR VS 0',
    'ICCAP_VAR VB 0',
    '# VD IG ID',
    ...v.map((x) => x + ' 0 0'),
    'END_DB',
  ].join('\n')
const fine = Array.from({ length: 16 }, (_, i) => i * 1e-10)
assert.equal(parseMdm(profile([...fine].reverse()), 'VD')[0].v.length, 16)
fine[5] = 3.5e-10
assert.throws(() => parseMdm(profile(fine), 'VD'), /monotone/)
assert.throws(
  () => parseMdm(profile([...Array(15).keys(), 15.000001]), 'VD'),
  /monotone/,
)
