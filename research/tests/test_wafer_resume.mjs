// Exercise the replay driver with temporary cache fixtures. No fitting required.
import assert from 'node:assert/strict'
import { spawnSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import {
  mkdirSync,
  mkdtempSync,
  readFileSync,
  readdirSync,
  rmSync,
  unlinkSync,
  writeFileSync,
} from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

const root = mkdtempSync(join(tmpdir(), 'spectra-resume-'))
const work = join(root, 'blocks')
const script = 'research/tests/replay_wafer.mjs'
const hash = (value) => createHash('sha256').update(value).digest('hex')
const save = (path, value) => writeFileSync(path, JSON.stringify(value))
function check(ok) {
  const result = spawnSync(process.execPath, [script, root, work], {
    encoding: 'utf8',
    timeout: 15000,
  })
  assert.ifError(result.error)
  assert.equal(result.status, ok ? 0 : 1, result.stderr)
  if (ok) assert.match(result.stdout, /Matched 648 of 648/)
  else assert.match(result.stderr, /AssertionError/)
}
try {
  mkdirSync(work)
  const { rows, ...signature } = JSON.parse(
    readFileSync(
      'services/analysis/app/research/atlas/overlay_study.json',
      'utf8',
    ),
  )
  for (let i = 0; i < rows.length; i += 27) {
    const { order, robust, scenario } = rows[i]
    save(
      join(
        root,
        'trial-' + [order, Number(robust), scenario].join('-') + '.json',
      ),
      {
        signature,
        batch: rows.slice(i, i + 27),
      },
    )
  }
  check(true)
  assert.deepEqual(readdirSync(work), [])
  const first = join(root, 'trial-1-0-0.json')
  const packet = JSON.parse(readFileSync(first))
  packet.batch[0].rms += 1e-9
  save(first, packet)
  check(false)
  unlinkSync(first)

  const identity = {
    signature,
    replay: hash(readFileSync(script)),
    order: 1,
    robust: false,
    scenario: 0,
    start: 0,
    chunk: 128,
  }
  const values = Array(2 * 27 * identity.chunk).fill(0)
  const sha256 = hash(JSON.stringify({ identity, values }))
  const path = join(work, 'seeds-1-0-0-0.json')
  // A stale script must fail even with a consistent checksum for its own data.
  const stale = { ...identity, replay: '0'.repeat(64) }
  save(path, {
    identity: stale,
    values,
    sha256: hash(JSON.stringify({ identity: stale, values })),
  })
  check(false)
  values[0] = 1
  save(path, { identity, values, sha256 })
  check(false)
  assert.deepEqual(readdirSync(work), ['seeds-1-0-0-0.json'])
  assert.equal(JSON.parse(readFileSync(path)).values[0], 1)
  console.log(
    'Verified complete cache, changed summary, stale producer and changed seed value',
  )
} finally {
  rmSync(root, { recursive: true, force: true })
}
