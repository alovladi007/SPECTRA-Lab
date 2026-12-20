// Exercise actual Studio exports using the packaged Alexandria and JARVIS data.
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { gunzipSync } from 'node:zlib'
import * as engine from '../../apps/web/src/app/dashboard/research/crystalSelection.ts'
import {
  reopenScreen,
  screenArchive,
} from '../../apps/web/src/app/dashboard/research/screenArchive.ts'

const read = (name) =>
  readFileSync(
    new URL(
      '../../services/analysis/app/research/atlas/' + name,
      import.meta.url,
    ),
  )
const portable = JSON.parse(gunzipSync(read('portable.json.gz')))
const links = JSON.parse(read('links.json'))
const geometry = JSON.parse(read('geometry.json'))
const manifest = JSON.parse(read('population.json')).manifest_sha256
const inputs = { portable, links, geometry, manifest }
const filters = {
  gap_min: 0.5,
  gap_max: 3,
  max_hull: 0.05,
  space_group: null,
  direct_margin: 0.05,
  element: null,
}
const paired = { kind: 'pairs', links, geometry, grade: 'close' }
const local = { kind: 'portable', records: portable.map(engine.split) }
const base = {
  mode: 0,
  filters,
  grade: 'close',
  query: '',
  page: 0,
  complete: false,
}
const decode = (d) => JSON.parse(JSON.stringify(d))
const run = (d, ctx = inputs) => reopenScreen(decode(d), ctx, engine)
function generate(settings = {}, study = false) {
  const request = { ...base, ...settings }
  const { mode, grade, query, filters: f } = request
  const source = mode === 0 ? { ...paired, grade } : local
  const result = engine.screenCollection(source, f, query)
  const extra = study ? engine.screenSensitivity(source, f, query) : undefined
  return decode(screenArchive(request, inputs, result, extra))
}
const second = generate({ page: 1 })
assert.equal(second.offset, 30)
assert.equal(second.rows.length, 30)
const reopened = await run(second)
assert.equal(reopened.page, 1)
assert.deepEqual(generate(reopened), second)
const complete = generate({ complete: true }, true)
assert.equal(complete.rows.length, 537)
assert.equal((await run(complete)).sensitivity.always.calculations, 494)
for (const grade of ['all', 'loose', 'unresolved', 'close']) {
  const empty = generate({ grade, query: 'no-such-jid', complete: true })
  const restored = await run(empty)
  assert.equal(restored.count, 0)
  assert.equal(restored.grade, grade)
}
const onHull = { mode: 1, filters: { ...filters, max_hull: 0 } }
const last = generate({ ...onHull, page: 747 })
assert.equal(last.rows.length, 25)
assert.equal(last.more, false)
assert.equal((await run(last)).page, 747)
const subset = generate(
  {
    ...onHull,
    complete: true,
    query: 'ga',
    filters: { ...onHull.filters, element: 'N' },
  },
  true,
)
assert(subset.rows.length > 0)
assert.deepEqual(generate(await run(subset), true), subset)
for (const change of [
  (d) => d.rows.reverse(),
  (d) => d.rows.pop(),
  (d) => (d.rows[1].volume_ratio += 1),
  (d) => (d.rows[0].ordinal = false),
  (d) => (d.filters.gap_max = 2.999),
  (d) => (d.filters.space_group = false),
  (d) => (d.filters.element = ' Na'),
  (d) => (d.filters.extra = 1),
  (d) => (d.manifest = 'wrong'),
  (d) => (d.geometryFilter = 'bad'),
  (d) => (d.units.gap = 'meV'),
  (d) => (d.offset = 29),
  (d) => (d.page = false),
  (d) => (d.more = false),
  (d) => d.audit.matches++,
  (d) => (d.credit = 'unrelated'),
  (d) => (d.scope = 'cohort'),
  (d) => (d.extra = true),
]) {
  const altered = decode(second)
  change(altered)
  await assert.rejects(run(altered))
}
const modified = decode(complete)
modified.sensitivity.commonIds.pop()
await assert.rejects(run(modified), /cutoff comparison/)
await assert.rejects(run({ ...last, filters }), /bounds/)
await assert.rejects(run({ ...last, query: 'Cl' }), /search/)
// Test the request boundary without access to a mounted index. The browser
// integration separately repeats this with the authenticated service.
let calls = 0
const page = { rows: last.rows, more: false }
const mounted = {
  ...inputs,
  mounted: async (url, query) => {
    calls++
    assert.equal(url, '/screen')
    assert.deepEqual(query, { ...filters, limit: 30, offset: 60 })
    return { ...page, query }
  },
}
const saved = decode(screenArchive({ ...base, mode: 2, page: 2 }, inputs, page))
await assert.rejects(run(saved), /signed-in/)
for (const edit of [
  { page: 334, offset: 10020 },
  { audit: {} },
  { query: 'si' },
  { filters: { ...filters, element: 'si' } },
  { filters: { ...filters, extra: 'bad' } },
]) {
  await assert.rejects(run({ ...saved, ...edit }, mounted))
}
assert.equal(calls, 0)
assert.deepEqual((await run(saved, mounted)).remote, page)
await assert.rejects(run({ ...saved, more: true }, mounted), /differ/)
await assert.rejects(
  run(saved, { ...mounted, mounted: async () => ({ ...page, query: {} }) }),
  /response/,
)
assert.equal(calls, 2)
console.log(
  'Verified paired screens, sensitivity, final on-hull page, empty cohorts, mounted request bounds and altered files',
)
