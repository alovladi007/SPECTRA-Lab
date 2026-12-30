// The original study records the byte hash of its numerical engine. Seed
// checkpoints additionally bind the unmodified replay driver. Stage those
// two historical inputs privately so changes in Studio cannot invalidate
// old checkpoints or silently influence a replay.
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import {
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { pathToFileURL } from 'node:url'

const [cache, work] = process.argv.slice(2)
if (!cache || !work)
  throw Error('Provide original trial directory and separate replay directory')

const ui = 'apps/web/src/app/dashboard/research/'
const atlas = 'services/analysis/app/research/atlas/overlay_study.json'
const driver = 'research/tests/replay_wafer.mjs'
const origin = process.cwd()
const manifest = 'research/release.json'
const stage = mkdtempSync(join(tmpdir(), 'spectra-wafer-'))
function place(name, source, expected) {
  const bytes = readFileSync(source)
  if (name !== manifest)
    assert.equal(
      createHash('sha256').update(bytes).digest('hex'),
      expected,
      name,
    )
  const path = join(stage, name)
  mkdirSync(dirname(path), { recursive: true })
  writeFileSync(path, bytes, { flag: 'wx' })
  return bytes
}
try {
  const release = JSON.parse(place(manifest, manifest))
  const signature = JSON.parse(place(atlas, atlas, release.artifacts[atlas]))
  place(
    driver,
    new URL('./wafer_release/driver.mjs', import.meta.url),
    'fd2c867f395fad667f364e48b8844a2446cfb474c5babe7c6f853217f0d48643',
  )
  place(
    ui + 'wafer.ts',
    new URL('./wafer_release/wafer.ts', import.meta.url),
    signature.engine,
  )
  const generator = ui + 'waferStudy.ts'
  const analysis = 'research/overlay_study.mjs'
  place(generator, generator, signature.generator)
  place(analysis, analysis, signature.analysis)
  process.argv[2] = resolve(cache)
  process.argv[3] = resolve(work)
  process.chdir(stage)
  await import(pathToFileURL(join(stage, driver)).href)
} finally {
  process.chdir(origin)
  rmSync(stage, { recursive: true, force: true })
}
