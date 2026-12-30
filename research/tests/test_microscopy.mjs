// The --emit stream feeds the independent NumPy, CSV and TIFF checks.
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'
import {
  analyzeField,
  centerOn,
  decode,
  regionCsv,
  spectrum,
  summarize,
  SIZE,
  WINDOW,
} from '../../apps/web/src/app/dashboard/research/microscopyModel.ts'
import { omeTiff } from '../../apps/web/src/app/dashboard/research/microscopyTiff.ts'

const raw = readFileSync('services/analysis/app/research/atlas/microscopy.json')
const atlas = JSON.parse(raw)
assert.equal(atlas.format, 'spectra.haadf.v1')
assert.equal(atlas.source.doi, '10.5281/zenodo.3988972')
assert.equal(atlas.source.license, 'CC BY 4.0')
assert.ok(raw.length < 1500000)
assert.equal(atlas.images.length, 6)
assert.equal(new Set(atlas.images.map((i) => i.sourceSha256)).size, 6)
assert.deepEqual(centerOn(-5, 500), { x: 0, y: 200 })
assert.deepEqual(centerOn(151.5, 299), { x: 52, y: 199 })
assert.throws(() => decode({ ...atlas.images[0], pitchNm: -1 }))
assert.throws(() => decode({ ...atlas.images[0], pixels: 'AA==' }))

const close = (a, b, tol = 1e-9) =>
  assert.ok(
    Math.abs(a - b) <= tol * Math.max(1, Math.abs(b)),
    a + ' differs from ' + b,
  )

// Reference calculation of one complex coefficient directly from measured pixels.
// This path has neither bit reversal nor twiddle tables.
function directPower(pixels, x, y, k, l) {
  let total = 0
  for (let j = 0; j < WINDOW; j++) {
    for (let i = 0; i < WINDOW; i++) total += pixels[(j + y) * SIZE + x + i]
  }
  const mean = total / WINDOW ** 2
  let real = 0,
    imag = 0
  for (let j = 0; j < WINDOW; j++) {
    const wy = Math.sin((Math.PI * j) / (WINDOW - 1)) ** 2
    for (let i = 0; i < WINDOW; i++) {
      const value =
        (pixels[(j + y) * SIZE + x + i] - mean) *
        wy *
        Math.sin((Math.PI * i) / (WINDOW - 1)) ** 2
      const angle = (-2 * Math.PI * (i * k + j * l)) / 256
      real += value * Math.cos(angle)
      imag += value * Math.sin(angle)
    }
  }
  return real ** 2 + imag ** 2
}

for (const [index, image] of atlas.images.entries()) {
  const field = analyzeField(image)
  const { contrast, pixels } = field
  const { summary } = contrast
  assert.equal(
    createHash('sha256').update(pixels).digest('hex'),
    image.pixelsSha256,
  )
  assert.ok(image.path.includes('HAADF.dm'))
  assert.ok(image.pitchNm >= 0.0075 && image.pitchNm < 0.031)
  assert.equal(image.x, Math.floor((image.width - SIZE) / 2))
  assert.equal(image.y, Math.floor((image.height - SIZE) / 2))
  assert.ok(Math.abs(summary.sideNm - 0.5) <= image.pitchNm)
  assert.equal(contrast.scores.length, (SIZE - 2 * summary.radius) ** 2)
  const probes = [
    [0, 0],
    [summary.peakX - summary.radius, summary.peakY - summary.radius],
    [contrast.width - 1, contrast.width - 1],
  ]
  for (const [x, y] of probes) {
    let total = 0
    const side = 2 * summary.radius + 1
    for (let j = y; j < y + side; j++) {
      for (let i = x; i < x + side; i++) total += pixels[j * SIZE + i]
    }
    close(
      contrast.scores[y * contrast.width + x],
      (total / side ** 2 - summary.median) / summary.sigma,
    )
  }
  const settings = {
    x: 40 * index,
    y: 200 - 34 * index,
    threshold: 2.25 + 0.5 * index,
    tolerancePct: index,
  }
  const selection = spectrum(
    pixels,
    image.pitchNm,
    settings,
    WINDOW,
    field.field,
  )
  close(
    selection.sample(-13, 7),
    directPower(pixels, settings.x, settings.y, -13, 7),
  )
  close(selection.sample(13, -7), selection.sample(-13, 7))
  const study = summarize(atlas.source, field, settings, selection)
  const { regions, spatialVariation } = study
  const [whole] = regions
  const quadrants = regions.slice(1, 5)
  assert.equal(regions.length, 6)
  for (const property of ['flagged', 'tested']) {
    assert.equal(
      whole.contrast[property],
      quadrants.reduce((sum, row) => sum + row.contrast[property], 0),
    )
  }
  for (const row of regions) {
    assert.ok(row.separation >= 87 && row.separation <= 90)
    for (const p of [row.a, row.b]) {
      assert.ok(p.nm > 0.19 && p.nm < 0.21)
      close(p.q * p.nm, 1)
    }
    const { lower, fraction, upper } = row.contrast
    assert.ok(lower <= fraction && fraction <= upper && upper <= 1)
    close(row.resolution, 1 / (row.size * image.pitchNm))
  }
  for (const key of ['a', 'b']) {
    close(
      spatialVariation[key].selectionScaleNm,
      (selection.axes[key].nm * settings.tolerancePct) / 100,
    )
    assert.ok(spatialVariation[key].sdNm > 0)
  }
  const high = centerOn(summary.peakX, summary.peakY)
  const highSpec = spectrum(pixels, image.pitchNm, high, WINDOW, field.field)
  const highStudy = summarize(
    atlas.source,
    field,
    { ...settings, ...high },
    highSpec,
  )
  close(highStudy.regions.at(-1).contrast.maximum, summary.maximum)
  const tiff = Buffer.from(omeTiff(study))
  const csv = regionCsv(study)
  assert.equal(csv.trimEnd().split('\r\n').length, 7)
  assert.ok(csv.includes(image.pixelsSha256))
  assert.equal(tiff.readUInt16LE(2), 42)
  assert.ok(tiff.includes('PhysicalSizeYUnit="nm"'))
  assert.ok(tiff.includes(image.pixelsSha256))
  assert.deepEqual(tiff.subarray(-SIZE * SIZE), Buffer.from(pixels))

  if (process.argv.includes('--emit'))
    console.log(JSON.stringify({ study, csv, tiff: tiff.toString('base64') }))
}
if (!process.argv.includes('--emit'))
  console.log(
    'Measured STEM fields, Fourier power, contrast coverage and exports passed for all six images.',
  )
