import React, { useMemo, useState, useRef, useEffect } from 'react'
import { omeTiff } from './microscopyTiff'
import { Export, Range, Reference, Stat, pct, save } from './common'
import {
  analyzeField,
  centerOn,
  decode,
  regionCsv,
  spectrum,
  summarize,
  SIZE,
  WINDOW,
  type Field,
  type MicroscopyAtlas,
  type MicroscopyImage,
  type MicroscopyStudy,
  type Location,
  type Peak,
  type Spectrum,
} from './microscopyModel'
import './microscopy.css'

const fmtPm = (nm: number) => (nm * 1000).toFixed(1) + ' pm'
const nm = (v: number) => v.toFixed(2) + ' nm'
const deg = (v: number) => v.toFixed(1) + '°'
const middle = { x: 100, y: 100 }

function saveTiff(label: string, study: MicroscopyStudy) {
  const link = document.createElement('a')
  link.download = label + '.ome.tiff'
  link.href = URL.createObjectURL(
    new Blob([omeTiff(study)], { type: 'image/tiff' }),
  )
  link.click()
  setTimeout(() => URL.revokeObjectURL(link.href), 5000)
}

function writePixels(
  ctx: CanvasRenderingContext2D,
  pixels: Uint8Array,
  contrast?: Field['contrast'],
  threshold = 3,
) {
  const frame = ctx.createImageData(SIZE, SIZE)
  for (let i = 0; i < pixels.length; i++) {
    frame.data[4 * i] =
      frame.data[4 * i + 1] =
      frame.data[4 * i + 2] =
        pixels[i]
    frame.data[4 * i + 3] = 255
  }
  if (contrast) {
    const {
      scores,
      width,
      summary: { radius },
    } = contrast
    for (let k = 0; k < scores.length; k++) {
      if (scores[k] < threshold) continue
      const index =
        (Math.floor(k / width) + radius) * SIZE + (k % width) + radius
      frame.data[4 * index] = 145 + 0.42 * pixels[index]
      frame.data[4 * index + 1] = 88 + 0.55 * pixels[index]
      frame.data[4 * index + 2] = 0.48 * pixels[index]
    }
  }
  ctx.putImageData(frame, 0, 0)
}

function Thumbnail({ image }: { image: MicroscopyImage }) {
  const ref = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const ctx = ref.current?.getContext('2d')
    if (ctx) writePixels(ctx, decode(image))
  }, [image])
  return <canvas ref={ref} width={SIZE} height={SIZE} aria-hidden="true" />
}

function Micrograph({
  field,
  point,
  move,
  threshold,
  overlay,
}: {
  field: Field
  point: Location
  move: (p: Location) => void
  threshold: number
  overlay: boolean
}) {
  const ref = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const ctx = ref.current?.getContext('2d')
    if (ctx)
      writePixels(
        ctx,
        field.pixels,
        overlay ? field.contrast : undefined,
        threshold,
      )
  }, [field, threshold, overlay])
  const pitch = field.image.pitchNm
  const scale = pitch * SIZE >= 8 ? 2 : pitch * SIZE >= 4 ? 1 : 0.5
  const length = scale / pitch
  const { x, y } = point
  const { peakX, peakY, radius } = field.contrast.summary
  const top = y > WINDOW / 2 ? 18 : 348
  const left = peakX < SIZE / 2 ? SIZE - length - 40 : 18
  return (
    <div>
      <div className="sp-row">
        <h3>Measured field</h3>
        <small>{nm(SIZE * pitch)} wide</small>
      </div>
      <button
        type="button"
        className="sp-micro-frame"
        aria-label="Position the measurement window"
        aria-describedby="sp-micro-move"
        onClick={(e) => {
          if (e.detail === 0) {
            move(middle)
            return
          }
          const b = e.currentTarget.getBoundingClientRect()
          move(
            centerOn(
              (SIZE * (e.clientX - b.left)) / b.width,
              (SIZE * (e.clientY - b.top)) / b.height,
            ),
          )
        }}
        onKeyDown={(e) => {
          const directions: Record<string, [number, number]> = {
            ArrowUp: [0, -1],
            ArrowDown: [0, 1],
            ArrowRight: [1, 0],
            ArrowLeft: [-1, 0],
          }
          const step = e.shiftKey ? 10 : 1
          const d = directions[e.key]
          if (d) {
            e.preventDefault()
            move(
              centerOn(
                x + WINDOW / 2 + step * d[0],
                y + WINDOW / 2 + step * d[1],
              ),
            )
          }
        }}
      >
        <canvas width={SIZE} height={SIZE} ref={ref} aria-hidden="true" />
        <svg viewBox="0 0 400 400" aria-hidden="true">
          <rect
            x={x + 1.5}
            y={y + 1.5}
            width={WINDOW - 3}
            height={WINDOW - 3}
            stroke="#00201c"
            strokeWidth={5}
            fill="none"
          />
          <rect
            x={x + 1.5}
            y={y + 1.5}
            width={WINDOW - 3}
            height={WINDOW - 3}
            stroke="#6affe9"
            strokeWidth={3}
            fill="none"
          />
          {overlay && (
            <rect
              x={peakX - radius}
              y={peakY - radius}
              width={radius * 2 + 1}
              height={radius * 2 + 1}
              stroke="white"
              strokeDasharray="5 3"
              strokeWidth={2}
              fill="none"
            />
          )}
          <g transform={'translate(' + left + ' ' + top + ')'}>
            <rect
              width={length + 22}
              height="39"
              rx="4"
              fill="#051321"
              opacity=".87"
            />
            <path d={'M11 28 h' + length} stroke="white" strokeWidth="4" />
            <text
              x={11 + length / 2}
              y={18}
              fill="white"
              fontWeight="600"
              textAnchor="middle"
              fontSize="16"
            >
              {scale} nm
            </text>
          </g>
        </svg>
      </button>
      <small id="sp-micro-move">
        Click a point or use the arrow keys to move the green window. Shift
        moves 10 pixels. Enter centers it.
      </small>
    </div>
  )
}

const bound = 8
function Spots({
  peak,
  letter,
  color,
}: {
  peak: Peak
  letter: string
  color: string
}) {
  const angle = (peak.angle * Math.PI) / 180
  const scale = (200 * peak.q) / bound
  const dx = Math.cos(angle) * scale
  const dy = Math.sin(angle) * scale
  return (
    <g>
      <path
        d={
          'M' +
          (200 - dx) +
          ' ' +
          (200 - dy) +
          ' L' +
          (200 + dx) +
          ' ' +
          (200 + dy)
        }
        stroke={color}
        strokeWidth="1.5"
        strokeDasharray="5 5"
        opacity=".8"
      />
      {[-1, 1].map((s) => (
        <circle
          key={s}
          cx={200 + s * dx}
          cy={200 + s * dy}
          r="15"
          stroke={color}
          strokeWidth="2"
          fill="none"
        />
      ))}
      <text
        x={200 + dx + 25}
        y={206 + dy}
        stroke="#041527"
        strokeWidth={4}
        paintOrder="stroke"
        fontSize="20"
        fontWeight="700"
        fill={color}
        textAnchor="middle"
      >
        {letter}
      </text>
    </g>
  )
}

function PowerMap({ spec }: { spec: Spectrum }) {
  const ref = useRef<HTMLCanvasElement>(null)
  const ramp = React.useId()
  // The displayed FFT uses observed log power at the integer samples.
  // The markers use fractional peak positions measured on the same grid.
  const half = Math.ceil(bound * spec.span)
  const side = 2 * half + 1
  const length = ((half + 0.5) * 400) / (2 * bound * spec.span)
  useEffect(() => {
    const ctx = ref.current?.getContext('2d')
    if (!ctx) return
    const frame = ctx.createImageData(side, side)
    for (let j = 0; j < side; j++) {
      for (let i = 0; i < side; i++) {
        const relative = spec.sample(i - half, j - half) / spec.top
        const z = Math.min(1, Math.max(0, 1 + (10 * Math.log10(relative)) / 42))
        const k = 4 * (j * side + i)
        frame.data[k] = 7 + 243 * z ** 2
        frame.data[k + 1] = 20 + 228 * z
        frame.data[k + 2] = 37 + 218 * z ** 0.7
        frame.data[k + 3] = 255
      }
    }
    ctx.putImageData(frame, 0, 0)
  }, [half, side, spec])
  return (
    <div>
      <div className="sp-row">
        <h3>Window spectrum</h3>
        <small>±8 nm⁻¹</small>
      </div>
      <div
        className="sp-micro-frame"
        role="img"
        aria-label={
          'Fourier power of the selected window. Repeat A ' +
          fmtPm(spec.axes.a.nm) +
          ', B ' +
          fmtPm(spec.axes.b.nm) +
          '.'
        }
      >
        <canvas
          ref={ref}
          width={side}
          height={side}
          style={{ width: length / 2 + '%', height: length / 2 + '%' }}
        />
        <svg viewBox="0 0 400 400" aria-hidden="true">
          <g stroke="#b2d0e1" strokeWidth="1" opacity=".4" fill="none">
            <path d="M0 200h400 M200 0v400" />
            {[3.5, 6.3].map((r) => (
              <circle
                key={r}
                cx="200"
                cy="200"
                r={25 * r}
                strokeDasharray="3 5"
              />
            ))}
          </g>
          <Spots peak={spec.axes.a} letter="A" color="#66f4d8" />
          <Spots peak={spec.axes.b} letter="B" color="#ffce7c" />
          <defs>
            <linearGradient id={ramp}>
              {[0, 0.25, 0.5, 0.75, 1].map((z) => (
                <stop
                  key={z}
                  offset={z}
                  stopColor={
                    'rgb(' +
                    [7 + 243 * z * z, 20 + 228 * z, 37 + 218 * z ** 0.7]
                      .map(Math.round)
                      .join(',') +
                    ')'
                  }
                />
              ))}
            </linearGradient>
          </defs>
          <rect
            x="77"
            y="14"
            width="250"
            height="11"
            rx="3"
            fill={'url(#' + ramp + ')'}
            stroke="#98b1c1"
          />
          <g fill="#e8f4ff" fontSize="15">
            <text x="15" y="25">
              −42 dB
            </text>
            <text x="385" y="25" textAnchor="end">
              0 dB
            </text>
            <path d="M18 364h50" stroke="#e8f4ff" strokeWidth={3} />
            <text x="18" y="385">
              2 nm⁻¹
            </text>
          </g>
        </svg>
      </div>
      <small>
        Each pair of opposite spots marks one repeat direction. The dashed
        circles bound the 3.5–6.3 nm⁻¹ search band.
      </small>
    </div>
  )
}

function Comparison({
  study,
  move,
}: {
  study: MicroscopyStudy
  move: (p: Location) => void
}) {
  const { regions, spatialVariation, settings, image } = study
  return (
    <div className="sp-panel">
      <h3>Spatial variation</h3>
      <p>
        Compare four nonoverlapping quadrants. Choose a quadrant to inspect its
        spectrum. Angles are measured clockwise from the image horizontal.
      </p>
      <div className="sp-scroll">
        <table aria-label="STEM measurements">
          <thead>
            <tr>
              <th>Region</th>
              <th>Origin (px)</th>
              <th>A (pm)</th>
              <th>B (pm)</th>
              <th>A normal</th>
              <th>B normal</th>
              <th>Acute angle</th>
              <th>Flagged</th>
              <th>Peak score</th>
            </tr>
          </thead>
          <tbody>
            {regions.map((r, i) => (
              <tr key={r.label} data-on={i === regions.length - 1}>
                <td>
                  {i > 0 && i < regions.length - 1 ? (
                    <button
                      type="button"
                      className="sp-link"
                      onClick={() => move({ x: r.x, y: r.y })}
                    >
                      {r.label}
                    </button>
                  ) : (
                    r.label
                  )}
                </td>
                <td>
                  {r.x}, {r.y}
                </td>
                <td>{(1000 * r.a.nm).toFixed(1)}</td>
                <td>{(1000 * r.b.nm).toFixed(1)}</td>
                <td>{deg(r.a.angle)}</td>
                <td>{deg(r.b.angle)}</td>
                <td>{deg(r.separation)}</td>
                <td>{pct(r.contrast.fraction, 2)}</td>
                <td>{r.contrast.maximum.toFixed(2)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="sp-micro-details">
        <div>
          <b>Variation across quadrants</b>
          {(['a', 'b'] as const).map((axis) => {
            const v = spatialVariation[axis]
            return (
              <p key={axis}>
                {axis.toUpperCase()} spans {fmtPm(v.minNm)} to {fmtPm(v.maxNm)}.
                Sample SD {fmtPm(v.sdNm)}.
              </p>
            )
          })}
        </div>
        <div>
          <b>Scale sensitivity</b>
          <p>
            {settings.tolerancePct === 0
              ? 'The record supplies pixel sizes without error bounds. Set an assumed tolerance to see its effect.'
              : 'A ±' +
                settings.tolerancePct +
                '% pitch change shifts the selected A period by ±' +
                fmtPm(spatialVariation.a.selectionScaleNm) +
                ' and B by ±' +
                fmtPm(spatialVariation.b.selectionScaleNm) +
                '.'}
          </p>
          <p>
            The {nm(WINDOW * image.pitchNm)} window has an unpadded Fourier bin
            of {regions[regions.length - 1].resolution.toFixed(3)} nm⁻¹.
          </p>
        </div>
      </div>
      <p className="sp-note">
        Spatial spread and scale sensitivity describe different effects. Neither
        gives a confidence interval. Drift, distortion and specimen tilt can
        shift apparent repeats.
      </p>
    </div>
  )
}

function Provenance({ study }: { study: MicroscopyStudy }) {
  const { image, source } = study
  return (
    <div className="sp-panel">
      <h3>Acquisition and reuse</h3>
      <p>
        <Reference href={'https://doi.org/' + source.doi}>
          {source.title}
        </Reference>{' '}
        · {source.version} ·{' '}
        <Reference href={source.licenseUrl}>{source.license}</Reference> ·{' '}
        <Reference href={'https://doi.org/' + source.paper}>
          Research article
        </Reference>
      </p>
      <p>{source.authors}.</p>
      <p>{source.changes}</p>
      <details>
        <summary>Show source, method and replay instructions</summary>
        <p>
          <code>{image.path}</code>
        </p>
        <p>
          The {image.width} × {image.height} original is cropped from column{' '}
          {image.x} and row {image.y}, counting from zero at the top left.
          Identifiers follow the deposited filenames. The 8-bit endpoints map to{' '}
          {image.low.toFixed(2)} and {image.high.toFixed(2)} source intensity
          units.
        </p>
        <p>
          Pixel SHA-256 <code>{image.pixelsSha256}</code>
        </p>
        <p>
          Subtract the regional mean, apply a separable Hann taper and pad to
          512 pixels for the full field or 256 for each smaller window. Fit the
          log power at each local maximum and its axial neighbors to estimate
          subpixel frequencies. The strongest two directions in the search band
          must differ by at least 45°. Local labels follow the closest
          full-field directions. The displayed map spans 42 dB below the
          strongest sampled peak in the band.
        </p>
        <p>
          Patch scores use complete square neighborhoods centered on valid
          pixels. Subtract the full-field median patch mean and divide by 1.4826
          times the median absolute deviation. Regional totals count patch
          centers inside each region. A patch can overlap its neighbors and the
          window boundary.
        </p>
        <p>
          The JSON download includes the measured crop, calibration, controls,
          measurements and source hashes. Run{' '}
          <code>python -m research.microscopy verify study.json</code> with the
          downloaded file to repeat the measurements using NumPy. The CSV gives
          one row per region. The OME-TIFF stores the grayscale crop, original
          pixel pitch and a separate rectangle for the active window.
        </p>
      </details>
    </div>
  )
}

function Measurement({
  image,
  data,
}: {
  image: MicroscopyImage
  data: MicroscopyAtlas
}) {
  const [point, move] = useState<Location>(middle)
  const [threshold, setThreshold] = useState(3)
  const [tolerance, setTolerance] = useState(0)
  const [overlay, setOverlay] = useState(true)
  const field = useMemo(() => analyzeField(image), [image])
  const selected = useMemo(
    () => spectrum(field.pixels, image.pitchNm, point, WINDOW, field.field),
    [field, image, point],
  )
  const study = useMemo(
    () =>
      summarize(
        data.source,
        field,
        { ...point, threshold, tolerancePct: tolerance },
        selected,
      ),
    [data, field, point, threshold, tolerance, selected],
  )
  const { patches, regions } = study
  const local = regions[regions.length - 1]
  const label = 'spectra-stem-' + image.id
  return (
    <>
      <div className="sp-micro-grid">
        <div className="sp-panel">
          <div className="sp-stats" aria-live="polite">
            <Stat
              label="Window repeat A"
              value={fmtPm(local.a.nm)}
              detail={local.a.q.toFixed(3) + ' nm⁻¹'}
            />
            <Stat
              label="Window repeat B"
              value={fmtPm(local.b.nm)}
              detail={local.b.q.toFixed(3) + ' nm⁻¹'}
            />
            <Stat
              label="Bright patches"
              value={pct(local.contrast.fraction, 1)}
              detail="of window centers"
            />
          </div>
          <div className="sp-micro-pair">
            <Micrograph
              field={field}
              point={point}
              move={move}
              threshold={threshold}
              overlay={overlay}
            />
            <PowerMap spec={selected} />
          </div>
          <div className="sp-micro-meta">
            <span>
              Pixel pitch <b>{(1000 * image.pitchNm).toFixed(3)} pm</b>
            </span>
            <span>
              Window <b>200 × 200 px</b>
            </span>
            <span>
              Origin{' '}
              <b>
                {point.x}, {point.y} px
              </b>
            </span>
          </div>
        </div>
        <div className="sp-panel sp-tools">
          <div>
            <h3>Review bright regions</h3>
            <p>
              Amber marks centers of {nm(patches.sideNm)} square patches at or
              above the cutoff. The dashed box marks the brightest patch.
            </p>
            <p>
              Peak score <b>{patches.maximum.toFixed(2)}</b> at {patches.peakX},{' '}
              {patches.peakY} px.
            </p>
          </div>
          <div className="sp-segment">
            <button
              type="button"
              onClick={() =>
                move(centerOn(patches.peakX + 0.5, patches.peakY + 0.5))
              }
            >
              Brightest patch
            </button>
            <button type="button" onClick={() => move(middle)}>
              Center
            </button>
          </div>
          <label>
            <input
              type="checkbox"
              checked={overlay}
              onChange={(e) => setOverlay(e.target.checked)}
            />
            Show bright patches
          </label>
          <Range
            label="Robust score cutoff"
            min={2}
            max={5}
            step={0.25}
            value={threshold}
            change={setThreshold}
          />
          <small>
            Moving the cutoff by ±0.5 changes the flagged share in this window
            from {pct(local.contrast.lower, 1)} to{' '}
            {pct(local.contrast.upper, 1)}.
          </small>
          <Range
            label="Assumed pitch tolerance"
            min={0}
            max={5}
            step={0.5}
            value={tolerance}
            change={setTolerance}
            unit="%"
          />
          <small>
            {tolerance > 0
              ? 'Scale alone contributes ±' +
                fmtPm(study.spatialVariation.a.selectionScaleNm) +
                ' to A and ±' +
                fmtPm(study.spatialVariation.b.selectionScaleNm) +
                ' to B.'
              : 'Use a tolerance to test calibration sensitivity.'}
          </small>
        </div>
      </div>
      <div className="sp-row">
        <small>
          Contrast can also reflect thickness or scan artifacts. These flags
          cannot identify a chemical species, defect or failure mechanism.
        </small>
        <div className="sp-segment">
          <Export
            label="Export STEM study"
            action={() =>
              save(label + '.json', JSON.stringify(study), 'application/json')
            }
          />
          <Export
            label="Export OME-TIFF"
            action={() => saveTiff(label, study)}
          />
          <Export
            label="Export regions"
            action={() => save(label + '.csv', regionCsv(study), 'text/csv')}
          />
        </div>
      </div>
      <Comparison study={study} move={move} />
      <Provenance study={study} />
    </>
  )
}

export function Microscopy({ data }: { data: MicroscopyAtlas }) {
  const [index, setIndex] = useState(0)
  const image = data.images[index]
  return (
    <section className="sp-work sp-micro">
      <div className="sp-heading">
        <div>
          <h2>STEM microscopy</h2>
          <p>
            Inspect projected atomic repeats and unusually bright regions in six
            measured Al–Zn–Mg alloy fields.
          </p>
        </div>
        <span className="sp-status">HAADF-STEM · {image.condition}</span>
      </div>
      <div className="sp-micro-strip" role="group" aria-label="Measured fields">
        {data.images.map((entry, i) => (
          <button
            type="button"
            key={entry.id}
            aria-pressed={i === index}
            aria-label={entry.id + ' ' + entry.condition}
            onClick={() => setIndex(i)}
          >
            <Thumbnail image={entry} />
            <span>
              <b>{entry.id.toUpperCase()}</b>
              <small>{entry.condition.split(' · ')[0]}</small>
            </span>
          </button>
        ))}
      </div>
      <Measurement data={data} image={image} key={image.id} />
    </section>
  )
}
