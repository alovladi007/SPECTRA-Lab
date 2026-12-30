import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { createHash } from 'node:crypto'
import { reduced } from '../../apps/web/src/app/dashboard/research/materialModel.ts'
import {
  buildGraph,
  comparisonFormula,
  find,
  trace,
  kinds,
} from '../../apps/web/src/app/dashboard/research/evidenceNetwork.ts'
const data = {}
for (const key of [
  'materials',
  'structures',
  'links',
  'publications',
  'reported',
  'measured',
  'junction',
  'sky',
  'sem',
  'proposals',
  'evidence',
]) {
  data[key] = JSON.parse(
    readFileSync('services/analysis/app/research/atlas/' + key + '.json'),
  )
}
const g = buildGraph(data)
const count = Object.fromEntries(kinds.map((k) => [k, find(g, '', k, 0).total]))
console.log(count, g.nodes.size, g.edges.length)
assert.equal(count.Patent, 14)
assert.equal(count.Material, 5079)
assert.equal(count.Calculation, 13071)
assert.equal(g.nodes.size, 39501)
assert.equal(g.edges.length, 47783)
assert.equal(
  count.Measurement,
  data.measured.index.length +
    data.sky.pairs.length +
    Object.keys(data.junction.traces).length +
    data.sem.images.length,
)
assert.equal(
  g.nodes.size,
  Object.values(count).reduce((n, m) => n + m),
)
assert.equal(
  g.edges.length * 2,
  Array.from(g.neighbors.values()).reduce((n, m) => n + m.length, 0),
)
const portable = new Set()
for (const [id, node] of g.nodes) {
  assert.ok(node.name && node.note && !node.id.includes('undefined'), id)
  if (node.ref) assert.equal(new URL(node.ref).protocol, 'https:')
  const links = g.neighbors.get(id)
  assert.ok(links.length > 0, id)
  if (node.kind === 'Material' || node.kind === 'Calculation') {
    assert.equal(
      reduced(comparisonFormula(node, data.materials, true)),
      node.composition,
    )
    const sample = comparisonFormula(node, data.materials, false)
    assert.equal(!!sample, !!data.materials.formulas[node.composition])
    if (sample) portable.add(node.composition)
  }
  if (node.kind === 'Calculation') {
    const compositions = links.filter(
      (l) => g.edges[l.edge].relation === 'has composition',
    )
    assert.equal(compositions.length, 1, id)
    assert.equal(compositions[0].node, 'composition:' + node.composition)
    const ref = node.provenance
    assert.equal(ref.source + ':' + ref.record, id)
    const source = data.materials.sources[ref.source]
    assert.equal(ref.releaseSHA256, source.sha256)
    if (ref.source === 'pbe') {
      assert(Number.isInteger(ref.shard))
      const [filename, digest, rows] = source.files[ref.shard]
      assert.equal(ref.archiveFile, filename)
      assert.equal(ref.archiveSHA256, digest)
      assert(
        Number.isInteger(ref.ordinal) && ref.ordinal >= 0 && ref.ordinal < rows,
      )
    } else {
      assert.equal(ref.shard, null)
      assert.equal(ref.archiveSHA256, source.sha256)
    }
  }
  for (const l of links) {
    const e = g.edges[l.edge]
    assert.ok(e.basis)
    assert.deepEqual([e.from, e.to].sort(), [id, l.node].sort())
  }
}
assert.equal(portable.size, 54)

// Preserve case and normalize spelling, repeated species and ratios without
// turning search aliases into new evidence from publication titles.
for (const [query, expected] of [
  ['NaI', 'I1Na1'],
  ['INa', 'I1Na1'],
  ['I2NaNa', 'I1Na1'],
  ['BaS', 'Ba1S1'],
  ['BAs', 'As1B1'],
  ['CoS', 'Co1S1'],
  ['COS', 'C1O1S1'],
  ['Na2Zn(GeS3)2', 'Ge2Na2S6Zn1'],
  ['Na2ZnGe2S6', 'Ge2Na2S6Zn1'],
]) {
  assert.equal(
    find(g, query, 'Material').ids[0],
    'composition:' + expected,
    query,
  )
}
assert.equal(find(g, 'I2Na2', 'Calculation').total, 4)
assert.equal(find(g, 'Na2Zn(GeS3)0', 'Material').total, 0)
const titles = g.edges.filter((e) => e.relation === 'title contains')
assert.equal(
  new Set(titles.map((e) => e.from + '|' + e.to)).size,
  titles.length,
)
for (const e of titles) {
  const word = e.basis.split(' · ')[1]
  assert.equal(data.materials.formulas[g.nodes.get(e.to).composition], word)
  assert(
    g.nodes
      .get(e.from)
      .name.match(/[A-Za-z0-9]+/g)
      .includes(word),
  )
}
assert.equal(
  titles.filter(
    (e) =>
      e.from === 'doi:10.1016/j.jallcom.2017.09.037' &&
      e.to === 'composition:Ga1N1',
  ).length,
  1,
)
assert(!titles.some((e) => e.to === 'composition:O2Zr1'))

// Repeated statements should leave one relationship. Conflicting values
// for the same source record must fail instead of winning by input order.
const first = data.links[0]
const tiny = {
  ...data,
  materials: { ...data.materials, rows: [] },
  publications: { records: [] },
  reported: { catalog: {} },
  measured: { index: [] },
  proposals: { shortlist: [] },
  sky: { pairs: [] },
  junction: { traces: {} },
  sem: { images: [] },
  evidence: [],
  links: [first, first],
}
const duplicate = buildGraph(tiny)
assert.equal(
  duplicate.edges.filter((e) => e.relation === 'matched to').length,
  1,
)
assert.equal(
  duplicate.edges.filter((e) => e.relation === 'has composition').length,
  2,
)
for (const changes of [
  { ordinal: first.ordinal + 1 },
  { sg: first.sg - 1 },
  { gap: first.gap + 0.5 },
])
  assert.throws(
    () => buildGraph({ ...tiny, links: [first, { ...first, ...changes }] }),
    /Conflicting calculation metadata/,
  )
assert.throws(
  () =>
    buildGraph({
      ...tiny,
      materials: {
        ...tiny.materials,
        formulas: { ...tiny.materials.formulas, Ga1N1: 'GaAs' },
      },
    }),
  /Ambiguous title formula/,
)

const ids = new Set(data.materials.rows.map((r) => r.source + ':' + r.id))
for (const r of data.materials.rows) {
  const p = g.nodes.get(r.source + ':' + r.id).provenance
  assert.equal(p.shard, r.shard)
  assert.equal(p.ordinal, r.ordinal)
  assert.equal(p.cellSHA256, r.cell_digest ?? undefined)
}
for (const r of data.links) {
  const alex = g.nodes.get('pbe:' + r.id)
  assert.equal(alex.provenance.shard, r.shard)
  assert.equal(alex.provenance.ordinal, r.ordinal)
  assert.equal(alex.composition, r.composition)
  const jarvis = 'bulk:' + r.jid
  if (!ids.has(jarvis))
    assert.equal(g.nodes.get(jarvis).provenance.ordinal, null)
}

const parentIds = Array.from(
  new Set(data.proposals.shortlist.map((r) => r.parent)),
).sort()
assert.equal(parentIds.length, 73)
const projection = parentIds.map((id) => {
  const node = g.nodes.get('pbe:' + id)
  return [id, node.composition, node.provenance.shard, node.provenance.ordinal]
})
// Golden projection from 73 primary-key reads of the released Alexandria
// database. Pass the database path to compare all tuples directly as well.
assert.equal(
  createHash('sha256').update(JSON.stringify(projection)).digest('hex'),
  '4b16f31ce7c22c584efadffae82065d0dd777955023dcffc551609d0e46cf4ec',
)
if (process.argv[2]) {
  const { DatabaseSync } = await import('node:sqlite')
  const db = new DatabaseSync(process.argv[2], { readOnly: true })
  try {
    const query = db.prepare(
      'SELECT id,composition,shard,ordinal FROM material WHERE id=?',
    )
    for (const row of projection)
      assert.deepEqual(Object.values(query.get(row[0])), row)
  } finally {
    db.close()
  }
}
for (const r of data.proposals.shortlist) {
  const parent = g.nodes.get('pbe:' + r.parent)
  assert.equal(parent.provenance.ordinal, r.ordinal)
  assert.equal(parent.provenance.shard, r.shard)
  assert.equal(
    trace(
      g,
      'candidate:' + r.formula,
      'composition:' + parent.composition,
      false,
    ).length,
    2,
  )
}
assert.throws(
  () =>
    buildGraph({
      ...data,
      proposals: {
        ...data.proposals,
        shortlist: [{ ...data.proposals.shortlist[0], parent_formula: 'Si' }],
      },
    }),
  /Parent composition/,
)
assert.equal(find(g, 'GaN', 'All').ids[0], 'composition:Ga1N1')
const gaas = find(g, 'GaAs', 'Material').ids[0]
const p = find(g, 'US3911376A', 'Patent').ids[0]
assert.equal(trace(g, gaas, p, false)[0].from, p)
assert.equal(trace(g, p, 'device:Laser diode', false).length, 1)
assert.equal(trace(g, gaas, 'device:Laser diode', false).length, 2)
assert.equal(trace(g, 'missing', p, true), null)
assert.deepEqual(trace(g, p, p, false), [])
assert.equal(
  trace(g, 'sky-pair:0', 'device:Field-effect transistor', false).length,
  2,
)
assert.ok(trace(g, 'topic:Photonics', gaas, true))
assert.equal(trace(g, 'topic:Photonics', gaas, false), null)
assert.equal(find(g, 'JVASP-1174', 'Calculation').ids[0], 'bulk:JVASP-1174')
assert.equal(g.nodes.get('bulk:JVASP-1174').cell, 'JVASP-1174')
assert.equal(find(g, '', 'Calculation', 5).ids.length, 5)
console.log('Verified every graph endpoint and both path modes.')
