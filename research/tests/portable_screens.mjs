// Accept the authenticated atlas and the exact filter cases from check_screen_parity.
import { readFileSync } from 'node:fs'
import { strict as assert } from 'node:assert'
import {
  screenCollection,
  split,
} from '../../apps/web/src/app/dashboard/research/crystalSelection.ts'
const { atlas, queries } = JSON.parse(readFileSync(0, 'utf8'))
const records = atlas.map(split)
const source = { kind: 'portable', records }
const screens = queries.map((query) => {
  const { rows, audit } = screenCollection(source, query, '')
  assert.equal(audit.matches, rows.length)
  assert.equal(audit.total, records.length)
  assert.equal(audit.compositions, new Set(rows.map((r) => r.composition)).size)
  return rows.map((r) => r.id)
})
process.stdout.write(JSON.stringify({ records, screens }))
