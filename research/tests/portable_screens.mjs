// Accept the authenticated atlas and the exact filter cases from check_screen_parity.
import { readFileSync } from 'node:fs'
import { strict as assert } from 'node:assert'
import {
  screenCollection,
  split,
} from '../../apps/web/src/app/dashboard/research/crystalSelection.ts'
const queries = JSON.parse(process.argv[2])
const records = JSON.parse(readFileSync(0, 'utf8')).map(split)
const source = { kind: 'portable', records }
const screens = queries.map((query) => {
  const { rows, audit } = screenCollection(source, query, '')
  assert.equal(audit.matches, rows.length)
  assert.equal(audit.total, records.length)
  assert.equal(audit.compositions, new Set(rows.map((r) => r.composition)).size)
  return rows.map((r) => r.id)
})
// The test redirects stdout to a temporary file. Emit bounded batches so
// neither process needs to retain a second decoded copy of the entire atlas.
for (let i = 0; i < records.length; i += 256) {
  process.stdout.write(
    records
      .slice(i, i + 256)
      .map((r) => JSON.stringify(r))
      .join('\n') + '\n',
  )
}
process.stdout.write(JSON.stringify(screens) + '\n')
