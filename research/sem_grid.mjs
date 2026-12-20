// Replay every discrete threshold, contrast direction, pool length and crop in Studio.
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'
import { once } from 'node:events'
import {
  original,
  measure,
  roughness,
  curvature,
  trimmed,
} from '../apps/web/src/app/dashboard/research/semModel.ts'
import { trimSizes } from '../apps/web/src/app/dashboard/research/semSensitivity.ts'

const read = (name) =>
  JSON.parse(readFileSync(new URL(name, import.meta.url), 'utf8'))
const atlas = read('../services/analysis/app/research/atlas/sem.json')
const sources = read('./sem_sources.json')
assert.equal(atlas.images.length, 4)
for (const frame of atlas.images) {
  const hash = createHash('sha256')
    .update(Buffer.from(frame.bmp, 'base64'))
    .digest('hex')
  assert.equal(hash, frame.sha256)
  assert.equal(hash, sources[frame.url.split('/').pop()])
  const scan = original(frame)
  const scale = 1000 / (frame.bar.at(-1) - frame.bar[0])
  for (const bright of [true, false])
    for (let percent = 35; percent <= 65; percent++) {
      const m = measure(scan, percent / 100, 60, 10, bright)
      for (const block of [1, 2, 4, 8])
        for (const trim of trimSizes) {
          const tracks = roughness(trimmed(m, trim), block)
          const model = tracks ? curvature(tracks) : null
          const row = {
            dose: frame.dose,
            bright,
            percent,
            block,
            trim,
            vertical: m.vertical,
            lines: m.lines.length,
            pitch: m.pitch * scale,
            width: m.width * scale,
            nominalWidth: (m.width * 400) / m.pitch,
            blocks: tracks?.tracked.length ?? 0,
            measured:
              tracks && model
                ? {
                    total: tracks.total,
                    edge: tracks.rawEdge3s * scale,
                    width: tracks.width3s * scale,
                    common: tracks.commonRms * scale,
                    pooledFraction: tracks.pooledFraction,
                    null95:
                      tracks.null95 === null ? null : tracks.null95 * scale,
                    tail: tracks.upperTail,
                    removed: tracks.removed3s * scale,
                    fraction: model.fraction,
                    withheld: model.withheld,
                    bow: model.pooled * scale,
                  }
                : null,
          }
          if (!process.stdout.write(JSON.stringify(row) + '\n'))
            await once(process.stdout, 'drain')
        }
    }
}
