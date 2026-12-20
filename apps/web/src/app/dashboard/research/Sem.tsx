import React, { useMemo, useRef, useState } from 'react'
import {
  original,
  measure,
  roughness,
  curvature,
  trimmed,
  SemAtlas,
  Scan,
} from './semModel'
import { Export, Range, Stat, Reference, pct, save } from './common'
import type { AuditRow } from './semSensitivity'
import { SemCropComparison } from './SemCropComparison'
export interface SemAudit {
  rows: AuditRow[]
}
function trimmedReduction(row: AuditRow) {
  const item = row.trims.find((t) => t?.trim === 128)
  return item ? pct(item.withheld, 1) : 'Unavailable'
}

const nm = (v: number) => v.toFixed(2) + ' nm'
const frameIds = [0, 1, 2, 3]
type ImageProof = {
  width: number
  height: number
  fileSha256: string
  rgbaSha256: string
}
type Uploaded = {
  raw: Scan
  url: string
  name: string
  proof: ImageProof | null
}
async function checksum(data: ArrayBuffer) {
  const hash = await globalThis.crypto.subtle.digest('SHA-256', data)
  return Array.from(new Uint8Array(hash), (v) =>
    v.toString(16).padStart(2, '0'),
  ).join('')
}
async function loadImage(file: File): Promise<Uploaded> {
  if (
    file.size > 8 * 1024 * 1024 ||
    !['image/png', 'image/jpeg', 'image/bmp'].includes(file.type)
  )
    throw Error('Use a PNG, BMP or JPEG up to 8 MiB.')
  const image = await createImageBitmap(file)
  try {
    const { width, height } = image
    if (
      width < 100 ||
      height < 100 ||
      width > 4096 ||
      height > 4096 ||
      width * height > 2400000
    )
      throw Error(
        'Choose a grayscale SEM crop, at least 100 × 100 and at most 2.4 megapixels.',
      )
    const canvas = document.createElement('canvas')
    canvas.width = width
    canvas.height = height
    const ctx = canvas.getContext('2d', { willReadFrequently: true })
    if (!ctx) throw Error('Browser image reader unavailable.')
    ctx.drawImage(image, 0, 0)
    const b = ctx.getImageData(0, 0, width, height).data
    const values = Array.from({ length: height }, (_, i) =>
      Array.from({ length: width }, (_, j) => {
        const k = 4 * (i * width + j)
        if (b[k + 3] !== 255) throw Error('Use an opaque image.')
        return 0.2126 * b[k] + 0.7152 * b[k + 1] + 0.0722 * b[k + 2]
      }),
    )
    const proof = globalThis.crypto?.subtle
      ? {
          width,
          height,
          fileSha256: await checksum(await file.arrayBuffer()),
          rgbaSha256: await checksum(b.slice().buffer),
        }
      : null
    return {
      proof,
      raw: { image: values, width, height },
      url: canvas.toDataURL(),
      name: file.name,
    }
  } finally {
    image.close()
  }
}
function Bow({
  curve,
  fit,
  scale,
  unit,
}: {
  curve: number[]
  fit: number[]
  scale: number
  unit: string
}) {
  const ceiling = Math.max(0.0001, ...curve.map(Math.abs), ...fit.map(Math.abs))
  const points = (y: number[]) =>
    y
      .map((v, i) => [70 + (590 * i) / (y.length - 1), 78 - (58 * v) / ceiling])
      .join(' ')
  return (
    <svg
      width="100%"
      viewBox="0 0 680 172"
      role="img"
      aria-label="Mean center displacement and fitted quadratic along the measured lines"
    >
      <path d="M70 20V136M70 78H660" stroke="#a5b5c1" />
      <polyline
        points={points(curve)}
        fill="none"
        stroke="#00746c"
        strokeWidth="1.7"
      />
      <polyline
        points={points(fit)}
        fill="none"
        stroke="#b85b0b"
        strokeWidth="2.4"
      />
      <g fill="#354f68" fontSize="12">
        <text x="5" y="21">
          +{(ceiling * scale).toFixed(2)}
        </text>
        <text x="5" y="136">
          −{(ceiling * scale).toFixed(2)}
        </text>
        <text x="5" y="82">
          {unit}
        </text>
        <text x="350" y="159" textAnchor="middle">
          Position along the lines →
        </text>
      </g>
    </svg>
  )
}

export function Sem({ data, audit }: { data: SemAtlas; audit: SemAudit }) {
  const request = useRef(0)
  const [loading, reading] = useState(false)
  const [i, choose] = useState(1),
    [cut, threshold] = useState(50),
    [block, pool] = useState(4),
    [crop, trim] = useState(0),
    [nominal, calibrate] = useState(false)
  const [visible, display] = useState(true),
    [upload, setUpload] = useState<Uploaded | null>(null),
    [message, notice] = useState(''),
    [footer, exclude] = useState(10),
    [units, changeUnits] = useState(''),
    [bright, polarity] = useState(true)
  const frame = data.images[i]
  const scan = useMemo(() => upload?.raw ?? original(frame), [frame, upload])
  const result = useMemo(() => {
    try {
      const m = measure(scan, cut / 100, upload ? footer : 60, 10, bright)
      const tracks = roughness(trimmed(m, crop), block)
      return { m, tracks, model: tracks ? curvature(tracks) : null }
    } catch (e) {
      return { error: (e as Error).message }
    }
  }, [scan, cut, block, crop, bright, upload, footer])
  const { m, tracks, model } = result
  const pixel = upload
    ? Number(units)
    : nominal && m
      ? 400 / m.pitch
      : 1000 / (frame.bar[10] - frame.bar[0])
  const valid = Number.isFinite(pixel) && pixel > 0 && pixel <= 1e6
  const scale = valid ? pixel : 1
  const size = (x: number) => (valid ? nm(x * pixel) : x.toFixed(2) + ' px')
  const ref = data.curve.find(([dose]) => dose === frame.dose)![1]
  const src = upload?.url ?? 'data:image/bmp;base64,' + frame.bmp
  const initialRows = audit.rows.filter((r) => r.cut === 0.5 && r.block === 4)
  const download = () =>
    save(
      'SPECTRA-SEM.json',
      JSON.stringify(
        {
          input: upload
            ? { local: upload.name }
            : { url: frame.url, dose: frame.dose, sha256: frame.sha256 },
          imageProof: upload?.proof,
          pixel_nm: valid ? pixel : null,
          calibration: upload
            ? 'manual'
            : nominal
              ? 'nominal pitch'
              : 'scale ticks',
          threshold: cut / 100,
          block,
          endTrim: crop,
          bright,
          units: 'pixels except pixel_nm',
          roi: { margin: 10, bottom: upload ? footer : 60 },
          measurement: m && {
            vertical: m.vertical,
            level: m.level,
            profile: m.profile,
            edges: m.lines,
            meanWidth: m.width,
            pitch: m.pitch,
          },
          tracks,
          model,
          limits:
            'Intensity crossings with unresolved instrument blur. No automatic correction applied.',
        },
        null,
        2,
      ),
    )
  const select = (j: number) => {
    request.current++
    reading(false)
    notice('')
    setUpload(null)
    notice('')
    polarity(true)
    trim(0)
    choose(j)
  }
  return (
    <>
      <div className="sp-heading">
        <div>
          <h2>SEM linewidth metrology</h2>
          <p>
            Compare four raw lithography images or measure a local grating.
            Choose a threshold and inspect every detected edge.
          </p>
        </div>
        {m && !loading && (
          <Export label="Export SEM analysis" action={download} />
        )}
      </div>
      <div className="sp-layout">
        <section className="sp-panel">
          <h3>
            {upload
              ? upload.name
              : 'Resist grating · ' + frame.dose + ' mJ/cm²'}
          </h3>
          {m ? (
            <div className="sp-stats">
              <Stat label="Mean linewidth" value={size(m.width)} />
              <Stat label="Median pitch" value={size(m.pitch)} />
              <Stat
                label="Complete lines"
                value={String(m.lines.length)}
                detail={m.vertical ? 'Vertical' : 'Horizontal'}
              />
            </div>
          ) : (
            <p className="sp-warning">{result.error}</p>
          )}
          <svg
            width="100%"
            viewBox={'0 0 ' + scan.width + ' ' + scan.height}
            role="img"
            aria-label="Electron micrograph with measured intensity crossings"
          >
            <image href={src} width={scan.width} height={scan.height} />
            {visible && m && (
              <g fill="none" strokeWidth={Math.max(0.85, scan.width / 930)}>
                {m.lines.map(([lo, hi], j) => (
                  <g key={j}>
                    {[lo, hi].map((p, k) => {
                      const x = m.margin + p + 0.5,
                        a = m.margin + crop,
                        b = m.margin + m.field.length - crop
                      return (
                        <path
                          key={k}
                          d={
                            m.vertical
                              ? 'M' + x + ' ' + a + ' V' + b
                              : 'M' + a + ' ' + x + ' H' + b
                          }
                          stroke={k ? '#ffcc5d' : '#40f7e1'}
                        />
                      )
                    })}
                  </g>
                ))}
              </g>
            )}
          </svg>
          <p className="sp-note">
            {visible
              ? 'Cyan marks entry into a line and amber marks exit. '
              : ''}
            The mean profile spans the full field inside the margins. End
            trimming affects only the along-line analysis.
          </p>
          {!upload && m && (
            <p>
              Source table · {ref} nm. Measured difference at the current
              settings · {nm(m.width * pixel - ref)}.{' '}
              {nominal
                ? 'Assumes an exact pitch of 400 nm.'
                : 'The 1 µm scale covers 150 pixels. The nominal grating pitch is 400 nm.'}
            </p>
          )}
        </section>
        <section className="sp-panel sp-tools">
          <h3>Image & calibration</h3>
          <label>
            Bath exposure
            <select
              value={upload ? 'local' : String(i)}
              onChange={(e) => select(Number(e.target.value))}
            >
              {upload && (
                <option value="local" disabled>
                  Local image
                </option>
              )}
              {frameIds.map((j) => (
                <option key={j} value={j}>
                  {data.images[j].dose} mJ/cm² ·{' '}
                  {data.images[j].vertical ? 'vertical' : 'horizontal'}
                </option>
              ))}
            </select>
          </label>
          <label>
            Open local grating
            <input
              type="file"
              accept="image/png,image/bmp,image/jpeg"
              onChange={async (e) => {
                const file = e.target.files?.[0]
                if (!file) return
                e.target.value = ''
                const id = ++request.current
                reading(true)
                notice('')
                try {
                  const next = await loadImage(file)
                  if (id !== request.current) return
                  notice('')
                  changeUnits('')
                  exclude(10)
                  trim(0)
                  polarity(true)
                  setUpload(next)
                } catch (err) {
                  if (id === request.current) notice((err as Error).message)
                } finally {
                  if (id === request.current) reading(false)
                }
              }}
            />
          </label>
          {loading && <span role="status">Reading the selected image…</span>}
          {message && (
            <span role="alert" className="sp-warning">
              {message}
            </span>
          )}
          <span className="sp-note">
            Align the lines with an image axis. Exclude scale annotations below
            the grating. Analysis stays in this browser.
          </span>
          {upload && !loading && (
            <details>
              <summary>Verify this image locally</summary>
              {upload.proof ? (
                <>
                  <p>
                    Keep the original file. Export SEM analysis includes its
                    name and SHA-256 checksums for the file and decoded pixels.
                    The image stays in this tab.
                  </p>
                  <p>
                    From the repository root, use NumPy and Pillow. Replace the
                    sample path with the original image.
                  </p>
                  <code>
                    python -m research.replay_sem SPECTRA-SEM.json --image
                    grating.png
                  </code>
                  <p className="sp-note">
                    The manual scale is a supplied value. A decoder that
                    produces different pixels will fail verification.
                  </p>
                </>
              ) : (
                <p>
                  Checksums are unavailable in this browser. Open Studio in a
                  secure context to create a verifiable report.
                </p>
              )}
            </details>
          )}
          {upload && (
            <label>
              Bottom margin (px)
              <input
                type="number"
                min="0"
                step="1"
                max={scan.height - 70}
                value={footer}
                onChange={(e) => exclude(Number(e.target.value))}
              />
            </label>
          )}
          {upload ? (
            <label>
              Manual scale (nm/px)
              <input
                type="number"
                value={units}
                placeholder="Leave blank for pixels"
                min="0"
                step="any"
                onChange={(e) => changeUnits(e.target.value)}
              />
            </label>
          ) : (
            <label>
              Length standard
              <select
                value={Number(nominal)}
                onChange={(e) => calibrate(e.target.value === '1')}
              >
                <option value="0">Scale bar</option>
                <option value="1">Nominal pitch</option>
              </select>
            </label>
          )}
          <div className="sp-readout">
            {valid ? pixel.toFixed(4) + ' nm/px' : 'Uncalibrated · pixels only'}
          </div>
          <Range
            label="Intensity threshold"
            value={cut}
            min={35}
            max={65}
            unit="%"
            change={threshold}
          />
          <label>
            Line contrast
            <select
              value={Number(bright)}
              onChange={(e) => polarity(e.target.value === '1')}
            >
              <option value="1">Bright lines</option>
              <option value="0">Dark spaces</option>
            </select>
          </label>
          <div className="sp-fields">
            <label>
              Pool along lines
              <select
                value={block}
                onChange={(e) => pool(Number(e.target.value))}
              >
                {[1, 2, 4, 8].map((v) => (
                  <option key={v} value={v}>
                    {v} px
                  </option>
                ))}
              </select>
            </label>
            <label>
              Trim each end
              <select
                value={crop}
                onChange={(e) => trim(Number(e.target.value))}
              >
                {[0, 16, 40, 80, 128].map((v) => (
                  <option key={v} value={v}>
                    {v} px
                  </option>
                ))}
              </select>
            </label>
          </div>
          <button
            className="sp-action"
            type="button"
            aria-pressed={visible}
            onClick={() => display(!visible)}
          >
            {visible ? 'Hide edges' : 'Show edges'}
          </button>
        </section>
      </div>
      {m && (
        <section className="sp-panel">
          <div className="sp-heading">
            <div>
              <h3>Shared curvature across lines</h3>
              <p>
                After removing each edge’s offset and slope, how much of a
                line’s remaining displacement can its neighbors predict?
              </p>
            </div>
          </div>
          {tracks && model ? (
            <>
              <div className="sp-stats">
                <Stat
                  label="Apparent edge 3σ"
                  value={size(tracks.rawEdge3s)}
                  detail="Pooled edge residuals"
                />
                <Stat
                  label="Apparent width 3σ"
                  value={size(tracks.width3s)}
                  detail="Exit minus entry"
                />
                <Stat
                  label="Held-out error reduction"
                  value={pct(model.withheld, 1)}
                  detail="Mean squared displacement"
                />
              </div>
              <div className="sp-layout">
                <div>
                  <Bow
                    curve={tracks.common}
                    fit={model.fit}
                    scale={scale}
                    unit={valid ? 'nm' : 'px'}
                  />
                  <p className="sp-note">
                    Teal shows the mean center displacement. Amber shows a
                    quadratic fit to all lines for visualization. The score
                    refits it separately with each line left out.
                  </p>
                </div>
                <div>
                  <div className="sp-readout">
                    Shared RMS · {size(tracks.commonRms)}
                    <br />
                    Retained blocks · {tracks.position.length} / {tracks.total}
                  </div>
                  <p>
                    {tracks.upperTail === null
                      ? 'The shift comparison requires every block.'
                      : 'In 499 circular shifts of individual traces, the estimated upper tail for shared RMS is ' +
                        pct(tracks.upperTail, 1) +
                        ' with a one-count adjustment.'}
                  </p>
                </div>
              </div>
              <p className="sp-note">
                Negative reduction means the prediction worsens the error.
                Imaging noise, blur and specimen shape remain unresolved. Shifts
                test alignment under an exploratory reference distribution. No
                correction is applied to the measured edges.
              </p>
            </>
          ) : (
            <p className="sp-warning">
              Too few fully tracked blocks. Use a shorter pool, less trimming or
              a clearer grating. At least 12 complete blocks and 80% coverage
              are required.
            </p>
          )}
        </section>
      )}
      <section className="sp-panel">
        <div className="sp-heading">
          <div>
            <h3>Four-frame sensitivity test</h3>
            <p>
              Bright lines at 50% threshold, scale-bar calibration and 4 px
              pooling. Compare the full field with a central crop.
            </p>
          </div>
          <Export
            label="Export sensitivity sweep"
            action={() =>
              save('SPECTRA-SEM-sweep.json', JSON.stringify(audit, null, 2))
            }
          />
        </div>
        <div className="sp-scroll">
          <table>
            <thead>
              <tr>
                <th>mJ/cm²</th>
                <th>Source width</th>
                <th>Measured</th>
                <th>Pitch</th>
                <th>Full reduction</th>
                <th>Trim 128 px</th>
                <th>Positive settings</th>
              </tr>
            </thead>
            <tbody>
              {initialRows.map((r, j) => (
                <tr key={r.dose}>
                  <td>
                    <Reference href={data.images[j].url}>
                      {r.dose} BMP
                    </Reference>
                  </td>
                  <td>{r.reported} nm</td>
                  <td>{nm(r.cd)}</td>
                  <td>{nm(r.pitch)}</td>
                  <td>{pct(r.withheld, 1)}</td>
                  <td>{trimmedReduction(r)}</td>
                  <td>
                    {
                      audit.rows.filter(
                        (t) => t.dose === r.dose && t.withheld > 0,
                      ).length
                    }{' '}
                    / 12
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <SemCropComparison rows={audit.rows} />
        <p>
          Each frame was tested at three thresholds and four pooling lengths.
          The three horizontal frames share a predictable bend that weakens when
          the ends are removed. Only the 50 mJ/cm² image is vertical.
          Orientation and exposure cannot be separated here.
        </p>
        <p className="sp-note">
          Original SEM images and{' '}
          <Reference href={data.table}>exposure table</Reference> ·{' '}
          <Reference href={'https://doi.org/' + data.doi}>
            E. Le Boulbar, University of Bath (2017)
          </Reference>{' '}
          ·{' '}
          <Reference href="https://creativecommons.org/licenses/by/4.0/">
            CC BY 4.0
          </Reference>
          . SPECTRA adds overlays, measurements and comparisons.
        </p>
      </section>
    </>
  )
}
