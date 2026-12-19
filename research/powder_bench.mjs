import fs from 'node:fs'
import readline from 'node:readline'
import zlib from 'node:zlib'
import { createHash } from 'node:crypto'
import { solve } from '../apps/web/src/app/dashboard/research/powderModel.ts'
const atlas = 'services/analysis/app/research/atlas/'
const content = fs.readFileSync(atlas + 'powder.json')
const db = JSON.parse(content)
const test = readline.createInterface({
  input: fs.createReadStream(process.argv[2]).pipe(zlib.createGunzip()),
  crlfDelay: Infinity,
})
const make = () => ({
  n: 0,
  top1: 0,
  top5: 0,
  both: 0,
  offset: 0,
  gain_cut: 0,
  match_cut: 0,
  correct_support: 0,
  mean_cosine: 0,
})
const out = {
  reference_sha256: createHash('sha256').update(content).digest('hex'),
  seed: 3953,
  gain_threshold: 0.04,
  score_threshold: 0.8,
  pure: make(),
  mixed: make(),
  missing: make(),
}
const csv = fs.createWriteStream(process.argv[3])
csv.write(
  'cohort,true_a,true_b,true_shift_bins,top,score,pair_a,pair_b,gain,estimated_shift_bins\n',
)
function score(database, kind, a, b, s, y) {
  const { hits, best, gain } = solve(database, y)
  const name = (i) => database.reference[i]?.[0] ?? ''
  const pair = [name(best.a), name(best.b)]
  const v = out[kind],
    first = name(hits[0].index),
    extra = gain >= out.gain_threshold
  v.n++
  v.top1 += Number(first === a)
  v.top5 += Number(hits.slice(0, 5).some((h) => name(h.index) === a))
  const both = Boolean(b) && pair.includes(a) && pair.includes(b)
  v.both += Number(both)
  v.offset += Number((extra ? best.shift : hits[0].shift) === s)
  v.gain_cut += Number(extra)
  v.match_cut += Number(hits[0].score >= out.score_threshold)
  v.correct_support += Number(b ? extra && both : !extra && first === a)
  v.mean_cosine += hits[0].score
  csv.write(
    [
      kind,
      a,
      b,
      s,
      first,
      hits[0].score,
      ...pair,
      gain,
      extra ? best.shift : hits[0].shift,
    ].join(',') + '\n',
  )
}
for await (const line of test) {
  const [a, b, s, y] = JSON.parse(line)
  if (!b && out.pure.n % 5 === 0)
    score(
      { ...db, reference: db.reference.filter((r) => r[0] !== a) },
      'missing',
      a,
      b,
      s,
      y,
    )
  score(db, b ? 'mixed' : 'pure', a, b, s, y)
  if (b && out.mixed.n % 200 === 0)
    console.log(out.mixed.n, out.mixed.both, out.pure.top1)
}
csv.end()
if (out.pure.n !== db.reference.length || out.mixed.n !== out.pure.n)
  throw Error('Incomplete benchmark')
for (const v of [out.pure, out.mixed, out.missing]) v.mean_cosine /= v.n
fs.writeFileSync(
  atlas + 'powder_validation.json',
  JSON.stringify(out, null, 2) + '\n',
)
console.log(out)
