import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { createHash } from 'node:crypto'
import {
  fileKey,
  parseExchange,
  providerLinks,
} from '../../apps/web/src/app/dashboard/research/federationModel.ts'
import { reduced } from '../../apps/web/src/app/dashboard/research/materialModel.ts'
import {
  fromRecord,
  parseStrictJson,
  packet,
  readStudy,
  initialSettings,
  metrics,
  cartesian,
  normalize,
} from '../../apps/web/src/app/dashboard/research/structureModel.ts'

const sha = 'e'.repeat(64)
const decode = (d, h = sha) => parseExchange(d, h, fromRecord, reduced)
assert.throws(() => parseStrictJson('{"meta":1,"meta":2}'), /Duplicate JSON/)
assert.throws(
  () => parseStrictJson('[{"a":{"id":1,"i\\u0064":2}}]'),
  /Duplicate JSON/,
)
assert.deepEqual(parseStrictJson('[{"id":"{}"},{"id":"key:"}]'), [
  { id: '{}' },
  { id: 'key:' },
])
assert.throws(() => parseStrictJson('{"id":}'), /Invalid JSON/)
assert.ok(providerLinks(reduced('NGa')).nomad.includes('%22GaN%22'))
assert.ok(
  providerLinks(reduced('Ga2N2')).aflow.includes('species(Ga,N),nspecies(2)'),
)
assert.throws(() => providerLinks('Si1&page_limit=6000'))
const silicon = JSON.parse(
  readFileSync('services/analysis/app/research/atlas/structures.json'),
)[0]
const { lattice, species, coords } = silicon.cell
const example = {
  meta: { api_version: '1.3.0', provider: { prefix: 'test' } },
  data: [
    {
      type: 'structures',
      id: silicon.id,
      attributes: {
        nsites: species.length,
        chemical_formula_reduced: 'Si',
        structure_features: [],
        dimension_types: [1, 1, 1],
        species: [
          {
            name: 'Silicon atom',
            chemical_symbols: ['Si'],
            concentration: [1],
          },
        ],
        species_at_sites: species.map(() => 'Silicon atom'),
        cartesian_site_positions: coords.map((v) => cartesian(lattice, v)),
        lattice_vectors: lattice,
      },
    },
  ],
}
const result = decode(example).rows[0]
assert.ok(result.cell, result.reason)
assert.equal(result.id, silicon.id)
assert.equal(result.lookupId, 'ext:test:' + fileKey(sha) + ':' + silicon.id)
assert.equal(result.cell.id, result.lookupId)
const second = decode(example, 'd'.repeat(64)).rows[0]
assert.equal(result.id, second.id)
assert.notEqual(result.lookupId, second.lookupId)
const sources = [second, result].map((r) => fromRecord(r.cell))
const replay = JSON.stringify(
  packet({ source: sources[1], settings: initialSettings() }),
)
assert.equal(readStudy(replay, sha, sources).source.id, result.lookupId)
assert.throws(
  () => readStudy(replay, sha, [sources[0]]),
  /referenced structure/,
)
const longest = decode({
  ...example,
  meta: { ...example.meta, provider: { prefix: 'v'.repeat(30) } },
  data: [{ ...example.data[0], id: 'a'.repeat(86) }],
}).rows[0]
assert.equal(longest.cell.id.length, 138)
assert.deepEqual(result.cell.cell.species, species)
const restored = normalize(result.cell.cell)
assert.ok(
  Math.abs(metrics(restored.lattice).volume - metrics(lattice).volume) < 1e-8,
)
const changed = (patch) =>
  decode({
    ...example,
    data: [
      {
        ...example.data[0],
        attributes: { ...example.data[0].attributes, ...patch },
      },
    ],
  }).rows[0]
assert.ok(
  changed({ lattice_vectors: [lattice[1], lattice[0], lattice[2]] }).cell,
)
for (const patch of [
  { nsites: 1 },
  { lattice_vectors: null },
  { structure_features: ['disorder'] },
  { chemical_formula_reduced: 'Ge' },
  { species: [] },
  { dimension_types: [1, 1, 0] },
  { space_group_it_number: 0 },
]) {
  assert.ok(changed(patch).reason)
}
assert.throws(() =>
  decode({ ...example, data: [...example.data, ...example.data] }),
)
assert.throws(() => decode({ ...example, errors: [{ detail: 'unavailable' }] }))
assert.throws(() => decode([]))
assert.throws(() => decode(example, 'bad'))
const lookupIds = new Map()
for (const path of process.argv.slice(2)) {
  const bytes = readFileSync(path),
    data = parseStrictJson(
      new TextDecoder('utf-8', { fatal: true }).decode(bytes),
    )
  const res = decode(data, createHash('sha256').update(bytes).digest('hex'))
  assert.equal(res.rows.length, (data.data ?? data).length)
  const ok = res.rows.filter((r) => r.cell)
  for (const [i, { id, lookupId, cell }] of res.rows.entries()) {
    const original = (data.data ?? data)[i]
    assert.equal(id, original.id ?? original.auid)
    assert.equal(
      lookupId,
      'ext:' + res.provider + ':' + fileKey(res.fileHash) + ':' + id,
    )
    if (lookupIds.has(lookupId))
      assert.equal(lookupIds.get(lookupId), res.fileHash)
    lookupIds.set(lookupId, res.fileHash)
    if (!cell) continue
    assert.equal(cell.id, lookupId)
    assert.ok(cell.credit.includes(res.fileHash))
    assert.ok(metrics(fromRecord(cell).cell.lattice).volume > 0)
  }
  console.log(
    path,
    ok.length,
    '/',
    res.rows.length,
    Array.from(new Set(res.rows.map((r) => r.reason).filter(Boolean))),
  )
}
console.log(
  'Validated OPTIMADE inputs, source identity, periodicity and response errors',
)
