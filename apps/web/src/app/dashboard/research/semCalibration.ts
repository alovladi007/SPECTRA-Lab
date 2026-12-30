import type { SemAtlas } from './semModel'

type Engine = Pick<
  typeof import('./semModel'),
  'original' | 'measure' | 'profileEdges'
>
const thresholds = Array.from({ length: 31 }, (_, i) => i + 35)
const mean = (values: number[]) =>
  values.reduce((sum, x) => sum + x, 0) / values.length
const range = (values: number[]) => ({
  min: Math.min(...values),
  max: Math.max(...values),
})

// Cutoff and scale interact: the nominal pitch scale depends on the centers
// detected at that cutoff. Compute it anew for each frame and threshold.
export function compareCalibration(atlas: SemAtlas, engine: Engine) {
  if (atlas.images.length !== 4) throw Error('Expected four Bath micrographs.')
  const frames = atlas.images.map((frame, i) => {
    const { dose, url, sha256, bar } = frame
    const reported = atlas.curve.find(([x]) => x === dose)?.[1]
    if (
      dose !== 50 + i * 10 ||
      bar.length !== 11 ||
      bar.some((v, j) => !Number.isFinite(v) || (j > 0 && v <= bar[j - 1])) ||
      !reported ||
      !Number.isFinite(reported) ||
      reported < 0
    )
      throw Error(
        'Check the exposure series, scale ticks and reference widths.',
      )
    const scale = 1000 / (bar[10] - bar[0])
    const { profile, vertical } = engine.measure(
      engine.original(frame),
      0.5,
      60,
      10,
      true,
    )
    const rows = thresholds.map((percent) => {
      const { pitch, widths } = engine.profileEdges(profile, percent / 100)
      const width = mean(widths)
      const ticksNm = width * scale
      const nominalNm = (width * 400) / pitch
      return {
        percent,
        lines: widths.length,
        pitchPx: pitch,
        widthPx: width,
        ticksNm,
        nominalNm,
        changeNm: nominalNm - ticksNm,
      }
    })
    const all = range(rows.flatMap((r) => [r.ticksNm, r.nominalNm]))
    return {
      dose,
      url,
      sha256,
      vertical,
      reportedNm: reported,
      scaleNmPerPx: scale,
      rows,
      all,
      change: range(rows.map((r) => r.changeNm)),
    }
  })
  const adjacent = frames.slice(1).map((next, i) => {
    const previous = frames[i]
    const paired = previous.rows.flatMap((r, j) => [
      r.ticksNm - next.rows[j].ticksNm,
      r.nominalNm - next.rows[j].nominalNm,
    ])
    return {
      from: previous.dose,
      to: next.dose,
      paired: range(paired),
      narrower: paired.filter((v) => v > 0).length,
      settings: paired.length,
      independentMinNm: previous.all.min - next.all.max,
    }
  })
  return {
    version: 1,
    doi: atlas.doi,
    table: atlas.table,
    tableSha256: atlas.table_sha256,
    roi: { margin: 10, bottom: 60 },
    bright: true,
    nominalPitchNm: 400,
    barNm: 1000,
    frames,
    adjacent,
  }
}
