// Measured HAADF-STEM fields with fixed acquisition calibration.
// No instrument model or assignment of elemental species is implied.
export type MicroscopyImage = {
  id: string
  condition: string
  path: string
  sourceSha256: string
  width: number
  height: number
  pitchNm: number
  x: number
  y: number
  low: number
  high: number
  pixelsSha256: string
  pixels: string
}
export type MicroscopyAtlas = {
  format: string
  source: {
    title: string
    authors: string
    version: string
    doi: string
    paper: string
    license: string
    licenseUrl: string
    archive: string
    archiveSha256: string
    changes: string
  }
  images: MicroscopyImage[]
}

export const SIZE = 400
export const WINDOW = 200
export const PRESETS = [
  { label: 'Top left', x: 0, y: 0 },
  { label: 'Top right', x: WINDOW, y: 0 },
  { label: 'Bottom left', x: 0, y: WINDOW },
  { label: 'Bottom right', x: WINDOW, y: WINDOW },
]
export type Location = { x: number; y: number }
export type Settings = Location & { threshold: number; tolerancePct: number }
export type Peak = { q: number; nm: number; angle: number }
type Axes = { a: Peak; b: Peak; separation: number; resolution: number }

export function decode(image: MicroscopyImage) {
  const binary = atob(image.pixels)
  if (
    binary.length !== SIZE * SIZE ||
    !(image.pitchNm > 0 && image.pitchNm <= 0.04)
  )
    throw Error('Invalid measured STEM field')
  return Uint8Array.from(binary, (c) => c.charCodeAt(0))
}

export function centerOn(x: number, y: number): Location {
  const limit = (p: number) =>
    Math.max(0, Math.min(SIZE - WINDOW, Math.round(p - WINDOW / 2)))
  return { x: limit(x), y: limit(y) }
}

function median(values: Float64Array) {
  values.sort()
  return (values[(values.length - 1) >> 1] + values[values.length >> 1]) / 2
}

// A summed-area table gives exact integer sums over complete square patches.
// Score each patch at its center. No zero padding, mirroring or intensity clipping.
export function contrastMap(pixels: Uint8Array, pitch: number) {
  const radius = Math.floor(0.25 / pitch)
  const side = 2 * radius + 1
  const width = SIZE - 2 * radius
  const row = SIZE + 1
  const prefix = new Uint32Array(row * row)
  for (let y = 0; y < SIZE; y++) {
    let sum = 0
    for (let x = 0; x < SIZE; x++) {
      sum += pixels[y * SIZE + x]
      prefix[(y + 1) * row + x + 1] = prefix[y * row + x + 1] + sum
    }
  }
  const scores = new Float64Array(width * width)
  let peak = 0
  for (let y = 0; y < width; y++) {
    for (let x = 0; x < width; x++) {
      const i = y * row + x
      const j = i + side * row
      const k = y * width + x
      scores[k] = prefix[j + side] - prefix[i + side] - prefix[j] + prefix[i]
      if (scores[k] > scores[peak]) peak = k
    }
  }
  const center = median(scores.slice())
  const sigma = median(scores.map((v) => Math.abs(v - center))) * 1.4826
  if (!sigma) throw Error('Field has no measurable patch variation')
  for (let i = 0; i < scores.length; i++)
    scores[i] = (scores[i] - center) / sigma
  return {
    scores,
    width,
    summary: {
      radius,
      sideNm: side * pitch,
      median: center / side ** 2,
      sigma: sigma / side ** 2,
      peakX: (peak % width) + radius,
      peakY: Math.floor(peak / width) + radius,
      maximum: scores[peak],
    },
  }
}

type Contrast = ReturnType<typeof contrastMap>
function coverage(
  { scores, width, summary: { radius } }: Contrast,
  { x, y }: Location,
  extent: number,
  threshold: number,
) {
  let tested = 0,
    flagged = 0,
    lower = 0,
    upper = 0,
    maximum = Number.NEGATIVE_INFINITY
  for (
    let j = Math.max(0, y - radius);
    j < Math.min(width, y + extent - radius);
    j++
  ) {
    for (
      let i = Math.max(0, x - radius);
      i < Math.min(width, x + extent - radius);
      i++
    ) {
      const v = scores[j * width + i]
      tested++
      if (v >= threshold) flagged++
      if (v >= threshold + 0.5) lower++
      if (v >= threshold - 0.5) upper++
      if (v > maximum) maximum = v
    }
  }
  return {
    tested,
    flagged,
    maximum,
    fraction: flagged / tested,
    lower: lower / tested,
    upper: upper / tested,
  }
}

// In-place radix-2 FFT across both axes. The 400 and 200 px Hann windows
// are padded to 512 and 256 respectively, solely to sample their spectra.
function fft(real: Float64Array, n: number) {
  const imag = new Float64Array(n * n)
  const cos = Float64Array.from({ length: n / 2 }, (_, k) =>
    Math.cos((-2 * Math.PI * k) / n),
  )
  const sin = Float64Array.from({ length: n / 2 }, (_, k) =>
    Math.sin((-2 * Math.PI * k) / n),
  )
  const reversed = new Uint16Array(n)
  for (let k = 1; k < n; k++)
    reversed[k] = (reversed[k >> 1] >> 1) | (((k & 1) * n) / 2)
  for (const stride of [1, n]) {
    for (let line = 0; line < n; line++) {
      const origin = stride === 1 ? line * n : line
      for (let index = 0; index < n; index++) {
        if (reversed[index] <= index) continue
        const i = origin + stride * index
        const j = origin + stride * reversed[index]
        const a = real[i],
          b = imag[i]
        real[i] = real[j]
        imag[i] = imag[j]
        real[j] = a
        imag[j] = b
      }
      for (let size = 2; size <= n; size *= 2) {
        const half = size / 2
        for (let block = 0; block < n; block += size) {
          const start = origin + stride * block
          for (let k = 0; k < half; k++) {
            const i = start + k * stride,
              j = i + stride * half
            const phase = k * (n / size)
            const a = real[j] * cos[phase] - imag[j] * sin[phase]
            const b = real[j] * sin[phase] + imag[j] * cos[phase]
            real[j] = real[i] - a
            imag[j] = imag[i] - b
            real[i] += a
            imag[i] += b
          }
        }
      }
    }
  }
  for (let k = 0; k < n * n; k++) real[k] = real[k] ** 2 + imag[k] ** 2
  return real
}

function separation(a: Peak, b: Peak) {
  const difference = Math.abs(a.angle - b.angle)
  return Math.min(difference, 180 - difference)
}

function refine(left: number, center: number, right: number) {
  const a = Math.log(Math.max(left, 1e-30))
  const b = Math.log(Math.max(center, 1e-30))
  const c = Math.log(Math.max(right, 1e-30))
  return (0.5 * (a - c)) / (a - 2 * b + c)
}

export function spectrum(
  pixels: Uint8Array,
  pitch: number,
  location: Location,
  extent: number,
  reference?: Axes,
) {
  const { x, y } = location
  const n = extent === SIZE ? 512 : 256
  const hann = Float64Array.from(
    { length: extent },
    (_, k) => 0.5 - 0.5 * Math.cos((2 * Math.PI * k) / (extent - 1)),
  )
  const real = new Float64Array(n * n)
  let average = 0
  for (let j = 0; j < extent; j++) {
    for (let i = 0; i < extent; i++) average += pixels[(y + j) * SIZE + x + i]
  }
  average /= extent ** 2
  for (let j = 0; j < extent; j++) {
    for (let i = 0; i < extent; i++)
      real[j * n + i] =
        (pixels[(y + j) * SIZE + x + i] - average) * hann[i] * hann[j]
  }
  const power = fft(real, n)
  const sample = (i: number, j: number) =>
    power[((j + n) % n) * n + ((i + n) % n)]
  const span = n * pitch
  const limit = Math.ceil(6.3 * span)
  const peaks: { value: number; peak: Peak }[] = []
  for (let row = 0; row <= limit; row++) {
    outer: for (let col = -limit; col <= limit; col++) {
      const frequency = Math.hypot(col, row) / span
      if ((row === 0 && col <= 0) || frequency < 3.5 || frequency > 6.3)
        continue
      const value = sample(col, row)
      for (let j = -1; j <= 1; j++) {
        for (let i = -1; i <= 1; i++) {
          if ((i || j) && value <= sample(col + i, row + j)) continue outer
        }
      }
      const u = col + refine(sample(col - 1, row), value, sample(col + 1, row))
      const v = row + refine(sample(col, row - 1), value, sample(col, row + 1))
      const q = Math.hypot(u, v) / span
      let angle = (Math.atan2(v, u) * 180) / Math.PI
      if (angle < -45) angle += 180
      else if (angle >= 135) angle -= 180
      peaks.push({ value, peak: { q, nm: 1 / q, angle } })
    }
  }
  peaks.sort((a, b) => b.value - a.value)
  const first = peaks[0]?.peak
  const second = peaks.find((p) => separation(first, p.peak) >= 45)?.peak
  if (!first || !second) throw Error('No pair of resolved STEM peaks')
  // A and B follow full-field peak directions, even if the local intensity order changes.
  const swap =
    reference &&
    separation(first, reference.a) + separation(second, reference.b) >
      separation(first, reference.b) + separation(second, reference.a)
  const a = swap ? second : first,
    b = swap ? first : second
  return {
    sample,
    span,
    top: peaks[0].value,
    axes: {
      a,
      b,
      separation: separation(a, b),
      resolution: 1 / (extent * pitch),
    },
  }
}

export type Spectrum = ReturnType<typeof spectrum>

export function analyzeField(image: MicroscopyImage) {
  const pixels = decode(image)
  const pitch = image.pitchNm
  const field = spectrum(pixels, pitch, { x: 0, y: 0 }, SIZE).axes
  const quadrants = PRESETS.map(
    (loc) => spectrum(pixels, pitch, loc, WINDOW, field).axes,
  )
  return {
    image,
    pixels,
    field,
    quadrants,
    contrast: contrastMap(pixels, pitch),
  }
}

export type Field = ReturnType<typeof analyzeField>

export function summarize(
  source: MicroscopyAtlas['source'],
  field: Field,
  settings: Settings,
  selected: Spectrum,
) {
  const { image, quadrants, contrast } = field
  const { x, y, threshold, tolerancePct } = settings
  function region(label: string, point: Location, size: number, axes: Axes) {
    return {
      label,
      x: point.x,
      y: point.y,
      size,
      ...axes,
      contrast: coverage(contrast, point, size, threshold),
    }
  }
  const regions = [
    region('Full field', { x: 0, y: 0 }, SIZE, field.field),
    ...PRESETS.map((p, i) => region(p.label, p, WINDOW, quadrants[i])),
    region('Selection', { x, y }, WINDOW, selected.axes),
  ]
  function uncertainty(axis: 'a' | 'b') {
    const values = quadrants.map((v) => v[axis].nm)
    const average = values.reduce((a, b) => a + b, 0) / values.length
    return {
      minNm: Math.min(...values),
      maxNm: Math.max(...values),
      sdNm: Math.sqrt(
        values.reduce((sum, value) => sum + (value - average) ** 2, 0) /
          (values.length - 1),
      ),
      selectionScaleNm: (selected.axes[axis].nm * tolerancePct) / 100,
    }
  }
  return {
    format: 'spectra.haadf.study.v1',
    source,
    image,
    settings,
    patches: contrast.summary,
    spatialVariation: { a: uncertainty('a'), b: uncertainty('b') },
    regions,
  }
}
export type MicroscopyStudy = ReturnType<typeof summarize>

export function regionCsv(study: MicroscopyStudy) {
  const { image, source, settings, patches } = study
  const header = [
    'archive_id',
    'condition',
    'dataset_doi',
    'dataset_title',
    'dataset_version',
    'license',
    'license_url',
    'authors',
    'changes',
    'source_file',
    'source_sha256',
    'crop_pixels_sha256',
    'region',
    'crop_x_px',
    'crop_y_px',
    'source_x_px',
    'source_y_px',
    'side_px',
    'pitch_nm_per_px',
    'a_period_nm',
    'b_period_nm',
    'a_cycles_per_nm',
    'b_cycles_per_nm',
    'a_normal_deg',
    'b_normal_deg',
    'acute_angle_deg',
    'unpadded_bin_cycles_per_nm',
    'assumed_scale_tolerance_pct',
    'patch_side_nm',
    'patch_cutoff',
    'valid_centers',
    'flagged_centers',
    'fraction',
    'fraction_at_cutoff_plus_half',
    'fraction_at_cutoff_minus_half',
    'max_robust_score',
  ]
  const rows = study.regions.map((r) => [
    image.id,
    image.condition,
    source.doi,
    source.title,
    source.version,
    source.license,
    source.licenseUrl,
    source.authors,
    source.changes,
    image.path,
    image.sourceSha256,
    image.pixelsSha256,
    r.label,
    r.x,
    r.y,
    image.x + r.x,
    image.y + r.y,
    r.size,
    image.pitchNm,
    r.a.nm,
    r.b.nm,
    r.a.q,
    r.b.q,
    r.a.angle,
    r.b.angle,
    r.separation,
    r.resolution,
    settings.tolerancePct,
    patches.sideNm,
    settings.threshold,
    r.contrast.tested,
    r.contrast.flagged,
    r.contrast.fraction,
    r.contrast.lower,
    r.contrast.upper,
    r.contrast.maximum,
  ])
  const quote = (value: string | number) =>
    typeof value === 'string'
      ? '"' + value.replaceAll('"', '""') + '"'
      : String(value)
  return (
    [header, ...rows].map((row) => row.map(quote).join(',')).join('\r\n') +
    '\r\n'
  )
}
