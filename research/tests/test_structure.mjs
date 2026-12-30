// Run with Node 22.18+. The optional --emit stream is consumed by the ASE check.
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import {
  analyze,
  angle,
  cartesian,
  cif,
  contactCsv,
  elements,
  formula,
  fromRecord,
  initialSettings,
  maxBytes,
  normalize,
  packet,
  parsePoscar,
  poscar,
  readStudy,
  replay,
  structureLibrary,
} from '../../apps/web/src/app/dashboard/research/structureModel.ts'

const read = (name) =>
  JSON.parse(
    readFileSync('services/analysis/app/research/atlas/' + name + '.json'),
  )
const records = read('structures'),
  relax = read('relax')
const library = structureLibrary(records, relax)
const close = (actual, expected, tolerance = 1e-8) =>
  assert.ok(Math.abs(actual - expected) < tolerance, actual + ' ≠ ' + expected)
const checksum = '4'.repeat(64)
assert.equal(elements.length, 118)
assert.equal(new Set(elements).size, 118)
assert.equal(records.length, 61)
assert.equal(new Set(library.map((s) => s.id)).size, 94)
assert.equal(library.filter((s) => s.warning).length, 2)
const silicon = library[0]
assert.equal(silicon.id, 'agm003157600')
const make = (source, settings = {}) => ({
  source,
  settings: { ...initialSettings(), ...settings },
})
function audit(study) {
  const data = packet(study)
  const restored = readStudy(JSON.stringify(data), checksum, library)
  assert.deepEqual(restored, study)
  const file = poscar(data.structure, study.source.id)
  const cell = parsePoscar(file)
  assert.deepEqual([...cell.species].sort(), [...data.structure.species].sort())
  cell.coords.forEach((p, i) => {
    const same = data.structure.coords.some(
      (q, j) =>
        data.structure.species[j] === cell.species[i] &&
        p.every((v, k) => Math.abs(v - q[k] - Math.round(v - q[k])) < 1e-12),
    )
    assert.ok(same)
  })
  const p1 = cif(data.structure, study.source)
  assert.match(p1, /_symmetry_Int_Tables_number 1/)
  const csv = contactCsv(data.neighbors, study.settings.focus)
  assert.equal(csv.trimEnd().split('\n').length, data.neighbors.length + 1)
  if (process.argv.includes('--emit'))
    console.log(JSON.stringify({ data, file, p1 }))
}
for (const source of library) audit(make(source))

// Known diamond Si in the Alexandria projection. The same four contacts must
// survive expansion and every change of the chosen central image.
const pristine = analyze(make(silicon))
close(pristine.frame.volume, 40.85717073689869)
assert.equal(pristine.rows.length, 4)
const angleSelection = make(silicon, { pair: [2, 3] })
const selected = packet(angleSelection)
assert.equal(selected.measurement.a, 2)
assert.equal(selected.measurement.b, 3)
close(selected.measurement.degrees, 109.471221, 1e-5)
assert.deepEqual(
  replay(JSON.parse(JSON.stringify(selected)), library),
  angleSelection,
)
assert.throws(() => analyze(make(silicon, { pair: [0, 0] })))
assert.throws(() => analyze(make(silicon, { pair: [0, 4] })))
const duplicated = JSON.stringify(silicon.cell).replace(
  '"species"',
  '"species": ["O"],"species"',
)
assert.throws(() => readStudy(duplicated, checksum, library), /Duplicate JSON/)
assert.throws(
  () =>
    readStudy(
      duplicated.replace('"species"', '"\\u0073pecies"'),
      checksum,
      library,
    ),
  /Duplicate JSON/,
)
const diamondLength = (Math.sqrt(3) * Math.cbrt(pristine.frame.volume * 4)) / 4
const tetrahedralAngle = (Math.acos(-1 / 3) * 180) / Math.PI
for (let focus = 0; focus < 16; focus++) {
  const { frame, rows } = analyze(make(silicon, { focus, repeats: [2, 2, 2] }))
  assert.equal(rows.length, 4)
  close(frame.volume, 8 * pristine.frame.volume)
  for (const a of rows) {
    close(a.distance, diamondLength, 3e-8)
    for (const b of rows)
      if (a !== b) close(angle(a.delta, b.delta), tetrahedralAngle, 1e-5)
  }
}
const changes = {
  repeats: [2, 2, 2],
  focus: 14,
  edits: [
    { site: 14, to: null },
    { site: 15, to: 'P' },
  ],
}
const study = make(silicon, changes)
const edited = analyze(study)
assert.equal(edited.vacancies, 1)
assert.equal(edited.substitutions, 1)
assert.equal(edited.frame.structure.species.length, 15)
assert.equal(formula(edited.frame.structure.species), 'Si14P')
assert.equal(edited.rows.filter((row) => row.element === 'P').length, 1)
assert.equal(edited.rows.length, 4)
assert.equal(analyze(make(silicon, { ...changes, focus: 15 })).rows.length, 3)
assert.deepEqual(silicon.cell.species, ['Si', 'Si'])
assert.equal(edited.changesPerCm3, 2e24 / edited.frame.volume)
audit(study)
audit(make(silicon, { ...changes, focus: 15 }))

// A skewed cell whose nearest image requires a translation outside ±1.
// Independent exhaustive enumeration validates image identities as well as radii.
const skew = {
  lattice: [
    [3, 0, 0],
    [6, 2.5, 0],
    [0, 0, 5],
  ],
  species: ['Si'],
  coords: [[0, 0, 0]],
}
const local = readStudy(JSON.stringify(skew), checksum, library)
const skewStudy = { ...local, settings: { ...initialSettings(), cutoff: 6 } }
const { rows } = analyze(skewStudy)
assert.equal(rows[0].distance, 2.5)
assert.deepEqual(rows[0].image, [-2, 1, 0])
const exhaustive = []
for (let a = -8; a <= 8; a++)
  for (let b = -8; b <= 8; b++)
    for (let c = -8; c <= 8; c++) {
      const d = Math.hypot(3 * a + 6 * b, 2.5 * b, 5 * c)
      if (d > 0 && d <= 6) exhaustive.push([a, b, c].join(','))
    }
assert.deepEqual(rows.map((r) => r.image.join(',')).sort(), exhaustive.sort())
audit(skewStudy)
const cubic = {
  ...skew,
  lattice: [
    [3, 0, 0],
    [0, 3, 0],
    [0, 0, 3],
  ],
}
const cube = readStudy(JSON.stringify(cubic), checksum, library)
assert.equal(analyze(make(cube.source, { cutoff: 3 })).rows.length, 6)
assert.equal(analyze(make(cube.source, { cutoff: 2.99 })).rows.length, 0)
assert.equal(analyze(make(cube.source, { cutoff: 6 })).rows.length, 32)
assert.deepEqual(cartesian(skew.lattice, [0.25, 0.5, 0.75]), [3.75, 1.25, 3.75])
// A valid non-reduced lattice can have face spacings well below 1 Å.
const thinBasis = {
  ...skew,
  lattice: [
    [3, 0, 0],
    [15, 2.5, 0],
    [0, 0, 5],
  ],
}
const thin = readStudy(JSON.stringify(thinBasis), checksum, library)
assert.deepEqual(analyze(thin).rows[0].image, [-5, 1, 0])
const degenerate = readStudy(
  JSON.stringify({
    ...skew,
    lattice: [
      [0.01, 0, 0],
      [0, 0.01, 0],
      [0, 0, 0.01],
    ],
  }),
  checksum,
  library,
)
assert.throws(() => analyze(degenerate), /Too many candidate/)
const cart =
  'Skew cell\r\n2\r\n3 0 0\r\n6 2.5 0\r\n0 0 5\r\nSi\r\n1\r\nCartesian\r\n3.75 1.25 3.75\r\n'
const parsed = parsePoscar(cart)
assert.deepEqual(parsed.lattice, [
  [6, 0, 0],
  [12, 5, 0],
  [0, 0, 10],
])
parsed.coords[0].forEach((n, i) => close(n, [0.25, 0.5, 0.75][i]))
assert.deepEqual(normalize({ ...skew, coords: [[-0.25, 1.5, 2]] }).coords, [
  [0.75, 0.5, 0],
])
for (const bad of [
  { ...skew, species: [] },
  { ...skew, species: ['Xx'] },
  { ...skew, coords: [[1, 2, Infinity]] },
  {
    ...skew,
    species: ['Si', 'C'],
    coords: [
      [0, 0, 0],
      [1, 0, 0],
    ],
  },
  { ...skew, lattice: [...skew.lattice].reverse() },
  { ...skew, lattice: [[0, 0, 0], ...skew.lattice.slice(1)] },
  {
    ...skew,
    lattice: [
      [0.000001, 0, 0],
      [0, 3, 0],
      [0, 0, 3],
    ],
  },
])
  assert.throws(() => normalize(bad))
for (const bad of [
  cart.replace('Cartesian', 'Selective dynamics'),
  cart.replace('3.75', 'NaN'),
  cart.replace('2\r\n', '0\r\n'),
  cart + '0 0 1',
  cart.replace('Si', 'C Si'),
  cart.replace('Si', 'Xx'),
  cart.replace('1\r\nCartesian', '1e13\r\nCartesian'),
  '{',
  JSON.stringify({ ...skew, coordinates: 'cartesian' }),
  ' '.repeat(maxBytes + 1),
])
  assert.throws(() => readStudy(bad, checksum, library))
for (const change of [
  { focus: -1 },
  { cutoff: NaN },
  { cutoff: 6.01 },
  { repeats: [0, 2, 1] },
  { repeats: [4, 4, 5] },
  { repeats: [1.5, 1, 1] },
  { edits: [{ site: 0, to: 'Si' }] },
  {
    edits: [
      { site: 0, to: null },
      { site: 1, to: null },
    ],
  },
  {
    edits: [
      { site: 0, to: 'P' },
      { site: 0, to: 'B' },
    ],
  },
  { edits: [{ site: 0, to: 'Silicon' }] },
])
  assert.throws(() => analyze(make(silicon, change)))
for (const change of [
  (p) => (p.neighbors[0].distance += 0.02),
  (p) => (p.source.credit = ''),
  (p) => (p.source.id = 'JVASP-91'),
  (p) => (p.settings.focus = 0),
  (p) => (p.settings.edits[0].to = 'Ge'),
  (p) => (p.format = 'fake'),
  (p) => (p.measurement.degrees += 0.1),
  (p) => (p.volume = null),
  (p) => p.occupiedSites.reverse(),
  (p) => (p.settings.unrecognized = true),
]) {
  const payload = structuredClone(packet(study))
  change(payload)
  assert.throws(() => replay(payload, library))
}
const foreign = fromRecord({
  ...records[0],
  id: 'OQMD-1',
  sg: null,
  source: 'OQMD',
  credit: 'Attribution',
  method: 'DFT',
  gap: null,
})
assert.equal(foreign.metadata.source, 'OQMD')
assert.equal(foreign.credit, 'Attribution')
const sheet = { ...cube.source, metadata: { source: 'JARVIS 2D' } }
const sheetResult = analyze(
  make(sheet, { repeats: [2, 3, 2], edits: [{ site: 1, to: 'P' }] }),
)
assert.equal(sheetResult.abAreaAngstrom2, 54)
assert.equal(sheetResult.projectedChangesPerCm2, 1e16 / 54)
assert.equal(sheetResult.changesPerCm3, 1e24 / 324)
assert.throws(() => replay(packet(make(foreign)), library))
if (process.argv[2] === '--mount') {
  // Optional, read-only sweep of the geometry database using the actual
  // client validation and periodic enumeration code. No cells are retained.
  const { DatabaseSync } = await import('node:sqlite')
  const { join } = await import('node:path')
  const { createHash } = await import('node:crypto')
  const { inflateSync } = await import('node:zlib')
  const samples = new Map(records.slice(1).map((r) => [r.id, r]))
  const catalog = read('materials').sources
  for (const key of ['2d', 'bulk', 'mp', 'oqmd']) {
    const db = new DatabaseSync(join(process.argv[3], key + '.sqlite'), {
      readOnly: true,
    })
    try {
      const manifest = JSON.parse(
        db.prepare('SELECT data FROM manifest').get().data,
      )
      assert.equal(manifest.source, key)
      assert.equal(manifest.sha256, catalog[key].sha256)
      assert.equal(manifest.rows, catalog[key].rows)
      const query = db.prepare(
        'SELECT id,formula,sg,method,gap,ordinal,cell_digest,sites,cell FROM material JOIN geometry USING (ordinal)',
      )
      const summary = {
        source: key,
        rows: 0,
        validated: 0,
        contacts: 0,
        excluded: {},
      }
      for (const row of query.iterate()) {
        const bytes = inflateSync(row.cell, { maxOutputLength: 1 << 20 })
        assert.equal(
          createHash('sha256').update(bytes).digest('hex'),
          row.cell_digest,
        )
        const cell = JSON.parse(bytes)
        assert.equal(cell.species.length, row.sites)
        if (key === 'bulk' && samples.has(row.id)) {
          const ref = samples.get(row.id)
          assert.deepEqual(ref.cell, cell)
          for (const field of ['ordinal', 'formula', 'gap', 'sg', 'method'])
            assert.equal(ref[field], row[field])
          samples.delete(row.id)
        }
        summary.rows++
        if (summary.rows % 100000 === 0)
          console.error(key, summary.rows, 'of', manifest.rows)
        try {
          const source = fromRecord({ ...row, source: manifest.label, cell })
          const result = analyze(make(source))
          summary.contacts += result.rows.length
          summary.validated++
        } catch (error) {
          const reason = error.message
          if (
            !/^(Use 1 to 512|Two sites coincide|Cell faces are too close|Too many candidate|More than 4,096|Provide three finite)/.test(
              reason,
            )
          )
            throw error
          summary.excluded[reason] = (summary.excluded[reason] ?? 0) + 1
        }
      }
      assert.equal(summary.rows, manifest.rows)
      assert.equal(
        db.prepare('SELECT count(*) n FROM geometry').get().n,
        manifest.rows,
      )
      console.log(JSON.stringify(summary))
    } finally {
      db.close()
    }
  }
  assert.equal(samples.size, 0)
} else if (process.argv[2] && process.argv[2] !== '--emit') {
  const text = readFileSync(process.argv[2], 'utf8')
  assert.equal(JSON.parse(text).format, 'SPECTRA-structure-v1')
  const report = readStudy(text, checksum, library)
  const recomputed = packet(report)
  console.log(
    report.source.id,
    recomputed.structure.species.length,
    'sites,',
    recomputed.neighbors.length,
    'contacts checked',
  )
}
if (!process.argv.includes('--emit'))
  console.log(
    'Structure library, periodic images, point defects, imports, exports and replay passed.',
  )
