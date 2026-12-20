import React, { useState, useMemo, useRef } from 'react'
import {
  assess,
  design,
  fit,
  benchmark,
  parseCSV,
  terms,
  Order,
  Mark,
  csv,
  Vector,
} from './wafer'
import { OverlayStudy } from './OverlayStudy'
import { FixedAudit } from './FixedAudit'
import type { WaferStudy } from './waferStudy'
import type { SitePlan } from './wafer'
import { planNames, commonHoldout } from './planComparison'
import { plans, budgets } from './waferStudy'
import { restorePlan, type LockedPlan } from './waferAudit'
import { Export, Range, save, Stat } from './common'
const display = [
  'Observed',
  'Fitted residual',
  'Held-out sectors',
  'Sampling plan',
]
const names = ['Affine', 'Quadratic', 'Cubic']
const nm = (v: number) => v.toFixed(2) + ' nm'
function MapView({
  rows,
  vectors,
  radius,
  selected,
  i,
  select,
}: {
  rows: Mark[]
  vectors: Vector[]
  radius: number
  selected: number[]
  i: number
  select: (i: number) => void
}) {
  const chosen = new Set(selected)
  const scale = 206 / radius
  const size = Math.max(0.01, ...vectors.map((v) => Math.hypot(v.dx, v.dy)))
  const gain = 24 / size
  const r = rows[i],
    v = vectors[i]
  return (
    <>
      <svg
        className="sp-wafer"
        viewBox="-248 -236 496 476"
        aria-label="Wafer overlay vector field, x right and y up"
        role="img"
      >
        <defs>
          <radialGradient id="sp-wafer-color">
            <stop stopColor="#203f5b" />
            <stop offset="1" stopColor="#10243e" />
          </radialGradient>
        </defs>
        <circle
          r="206"
          fill="url(#sp-wafer-color)"
          stroke="#6889a0"
          strokeWidth="2"
        />
        {[0.25, 0.5, 0.75].map((f) => (
          <circle
            key={f}
            r={206 * f}
            fill="none"
            stroke="#6b90a7"
            strokeWidth=".6"
            strokeDasharray="3 4"
          />
        ))}
        {[0, 60, 120].map((angle) => (
          <path
            key={angle}
            transform={'rotate(' + angle + ')'}
            d="M-206 0H206"
            stroke="#668298"
            strokeWidth=".6"
          />
        ))}
        <path
          d="M-7 207Q0 190 7 207"
          fill="#fff"
          stroke="#b0c9d5"
          strokeWidth="1.5"
        />
        <g fill="#54758b" fontSize="11" textAnchor="middle">
          <text y="-216">+Y</text>
          <text y="223">−Y</text>
          <text x="224" y="4">
            +X
          </text>
          <text x="-224" y="4">
            −X
          </text>
        </g>
        {rows.map(({ x, y }, j) => {
          const { dx, dy } = vectors[j]
          const length = Math.hypot(dx, dy)
          const stroke =
            j === i
              ? '#fff'
              : chosen.has(j)
                ? '#ffb855'
                : length / size > 0.65
                  ? '#f18e88'
                  : '#69ded2'
          const l = length * gain
          return (
            <g
              key={j}
              transform={'translate(' + x * scale + ' ' + -y * scale + ')'}
              style={{ cursor: 'pointer' }}
              onMouseEnter={() => select(j)}
              onClick={() => select(j)}
            >
              <title>
                {x} mm, {y} mm · {nm(length)}
              </title>
              {j === i && (
                <circle r={8} fill="none" stroke="#fcfff9" strokeWidth="1" />
              )}
              <circle r={chosen.has(j) ? 3 : 1.55} fill={stroke} />
              <g
                transform={
                  'rotate(' + (Math.atan2(-dy, dx) * 180) / Math.PI + ')'
                }
              >
                <path d={'M0 0H' + l} stroke={stroke} strokeWidth="1.5" />
                {l > 4 && <path d={'M' + l + ' 0l-4 -2v4z'} fill={stroke} />}
              </g>
              <circle r="5" fill="transparent" />
            </g>
          )
        })}
      </svg>
      <div className="sp-readout">
        <span>
          {r.x}, {r.y} mm
        </span>
        <span>
          Δx {nm(v.dx)} · Δy {nm(v.dy)}
        </span>
        <span>{nm(Math.hypot(v.dx, v.dy))}</span>
      </div>
      <div className="sp-row">
        <small>
          Vectors scaled per view. Red exceeds 65% of the largest vector (
          {nm(size)}). {selected.length ? 'Gold marks are sampled.' : ''}
        </small>
        <label>
          Site{' '}
          <select value={i} onChange={(e) => select(+e.target.value)}>
            {rows.map((_, j) => (
              <option key={j} value={j}>
                {j + 1}
              </option>
            ))}
          </select>
        </label>
      </div>
    </>
  )
}
export function Overlay({ study }: { study: WaferStudy }) {
  const [rows, setRows] = useState(() => benchmark()),
    [view, show] = useState(2),
    [selected, select] = useState(0)
  const [radius, setRadius] = useState(150),
    [inputRadius, input] = useState(150),
    [order, setOrder] = useState<Order>(3),
    [robust, setRobust] = useState(true),
    [budget, plan] = useState(36)
  const [source, label] = useState('Simulation · seed 413'),
    [error, report] = useState('')
  const [initialPlan, resume] = useState<LockedPlan>()
  const [revision, advance] = useState(0)
  const reading = useRef(0)
  const [strategy, setStrategy] = useState<SitePlan>('information')
  const outcomes = useMemo(
    () =>
      plans.map((method) => {
        try {
          return {
            model: assess(rows, radius, order, robust, budget, method),
            error: '',
          }
        } catch (e) {
          return {
            model: null,
            error:
              e instanceof Error
                ? e.message
                : 'Unable to fit the measurement grid.',
          }
        }
      }),
    [rows, radius, order, robust, budget],
  )
  const outcome = outcomes[plans.indexOf(strategy)]
  const m = outcome.model
  const comparison = useMemo(() => {
    const models = outcomes.flatMap(({ model }) => (model ? [model] : []))
    return models.length === plans.length ? commonHoldout(models) : null
  }, [outcomes])
  function replace(
    data: Mark[],
    r: number,
    origin: string,
    locked?: LockedPlan,
  ) {
    resume(locked)
    reading.current++
    advance((v) => v + 1)
    setRadius(r)
    setRows(data)
    label(origin)
    select(0)
    plan(locked?.budget ?? Math.min(36, data.length - 6))
    if (locked) {
      input(r)
      setOrder(locked.order)
      setRobust(locked.robust)
      setStrategy(locked.strategy)
    }
    report('')
  }
  return (
    <>
      <div className="sp-heading">
        <div>
          <h2>Wafer overlay</h2>
          <p>
            {source} · {radius * 2} mm · {rows.length} measurement sites ·
            Browser-only analysis
          </p>
        </div>
        {m && (
          <Export
            label="Export analysis"
            action={() =>
              save(
                'SPECTRA-overlay.json',
                JSON.stringify(
                  {
                    source,
                    units: { radius: 'mm', positions: 'mm', overlay: 'nm' },
                    coordinates: 'u = x/radius, v = y/radius',
                    designOrder: 'y then x ascending',
                    terms: terms.slice(0, m.coeff.x.length),
                    rows,
                    analysis: m,
                    commonHoldout: comparison,
                    indices:
                      'Zero-based row indices. Sector labels start at −180 degrees. Research use only.',
                  },
                  null,
                  2,
                ),
              )
            }
          />
        )}
      </div>
      <div className="sp-layout">
        <section className="sp-panel">
          {m ? (
            <>
              <div className="sp-stats">
                <Stat label="Observed RMS" value={nm(m.raw.rms)} />
                <Stat
                  label="Held-out RMS"
                  value={nm(m.blocked.rms)}
                  detail="6 angular sectors"
                />
                <Stat
                  label="Unsampled RMS"
                  value={nm(m.planning.rms)}
                  detail={rows.length - budget + ' sites'}
                />
              </div>
              <div className="sp-segment">
                {display.map((t, j) => (
                  <button
                    key={t}
                    aria-pressed={view === j}
                    onClick={() => show(j)}
                  >
                    {t}
                  </button>
                ))}
              </div>
              <MapView
                rows={rows}
                vectors={[rows, m.residuals, m.cv, m.predicted][view]}
                radius={radius}
                selected={view === 3 ? m.selection : []}
                i={selected}
                select={select}
              />
              <p className="sp-note">
                {
                  [
                    'Measured displacement relative to each nominal mark.',
                    'Residuals after fitting the full wafer. These include sites used for fitting.',
                    'Each vector is the residual from a model that never saw its 60° sector.',
                    'The model fits gold sites only. Unsampled RMS excludes them.',
                  ][view]
                }
              </p>
            </>
          ) : (
            <p role="alert">{outcome.error}</p>
          )}
        </section>
        <section className="sp-panel sp-tools">
          <h3>Distortion model</h3>
          <label>
            Polynomial order
            <select
              value={order}
              onChange={(e) => setOrder(+e.target.value as Order)}
            >
              {names.map((t, i) => (
                <option key={i} value={i + 1}>
                  {t}
                </option>
              ))}
            </select>
          </label>
          <label>
            Estimator
            <select
              value={robust ? 'huber' : 'ols'}
              onChange={(e) => setRobust(e.target.value === 'huber')}
            >
              <option value="huber">Robust · vector Huber</option>
              <option value="ols">Ordinary least squares</option>
            </select>
          </label>
          <label>
            Site selection
            <select
              value={strategy}
              onChange={(e) => {
                setStrategy(e.target.value as SitePlan)
                show(3)
              }}
            >
              {plans.map((key) => (
                <option key={key} value={key}>
                  {planNames[key]}
                </option>
              ))}
            </select>
          </label>
          <Range
            label="Site budget"
            min={14}
            max={Math.min(rows.length - 5, 120)}
            value={budget}
            change={plan}
          />
          {m && (
            <Export
              label="Export site positions"
              action={() =>
                save(
                  'SPECTRA-sites.csv',
                  [
                    'x_mm,y_mm',
                    ...m.selection.map((i) => rows[i].x + ',' + rows[i].y),
                  ].join('\n') + '\n',
                  'text/csv',
                )
              }
            />
          )}
          <p className="sp-note">
            All plans start with the same anchors. D-optimal adds sites by
            information gain. Space filling adds the most distant site.
            Alternating switches between the two, starting with distance. Only
            positions enter site selection.
          </p>
          <h3>Measurement file</h3>
          <button
            className="sp-link"
            onClick={() =>
              save('SPECTRA-example.csv', csv(benchmark()), 'text/csv')
            }
          >
            Download simulated CSV
          </button>
          <label>
            Import diameter
            <select
              value={inputRadius}
              onChange={(e) => input(+e.target.value)}
            >
              <option value={150}>300 mm</option>
              <option value={100}>200 mm</option>
            </select>
          </label>
          <label>
            Open CSV
            <input
              type="file"
              accept=".csv,text/csv"
              onChange={async (e) => {
                const file = e.target.files?.[0]
                e.target.value = ''
                if (!file) return
                const token = ++reading.current
                try {
                  if (file.size > 300000)
                    throw Error('Limit the file to 300 kB.')
                  const values = parseCSV(await file.text(), inputRadius)
                  if (token !== reading.current) return
                  replace(values, inputRadius, 'Imported CSV')
                } catch (err) {
                  if (token !== reading.current) return
                  report(
                    (err instanceof Error ? err.message : 'Invalid file.') +
                      ' Current data retained.',
                  )
                }
              }}
            />
          </label>
          <label>
            Open locked plan
            <input
              type="file"
              accept=".json,application/json"
              onChange={async (e) => {
                const file = e.target.files?.[0]
                e.target.value = ''
                if (!file) return
                const token = ++reading.current
                try {
                  if (file.size > 750000) throw Error('Plan exceeds 750 kB.')
                  const text = new TextDecoder('utf-8', {
                    fatal: true,
                    ignoreBOM: true,
                  }).decode(await file.arrayBuffer())
                  if (token !== reading.current) return
                  const restored = restorePlan(text, plans, budgets, {
                    benchmark,
                    csv,
                    parseCSV,
                    design,
                    fit,
                  })
                  replace(
                    restored.rows,
                    restored.protocol.radius,
                    restored.reference,
                    restored.protocol,
                  )
                } catch (err) {
                  if (token !== reading.current) return
                  report(
                    (err instanceof Error && !(err instanceof SyntaxError)
                      ? err.message
                      : 'Invalid plan file.') + ' Current data retained.',
                  )
                }
              }}
            />
          </label>
          <small>
            Opening a verified plan replaces this reference wafer, restores the
            fixed audit and clears any later wafer results. Save current work
            first.
          </small>
          {error && (
            <p className="sp-warning" role="alert">
              {error}
            </p>
          )}
          <small>
            Use the header <code>x_mm,y_mm,dx_nm,dy_nm</code>. Supply 24–1,500
            unique sites. Coordinates start at the center, with +x right and +y
            up. Ties in the main site selection use ascending y then x. Exported
            indices refer to the original row order. Switching tabs clears this
            analysis.
          </small>
          <button
            className="sp-link"
            onClick={() => {
              input(150)
              replace(benchmark(), 150, 'Simulation · seed 413')
            }}
          >
            Restore simulation
          </button>
        </section>
      </div>
      <FixedAudit
        key={revision}
        initialPlan={initialPlan}
        rows={rows}
        radius={radius}
        order={order}
        robust={robust}
        source={source}
      />
      <OverlayStudy
        study={study}
        order={order}
        robust={robust}
        active={strategy}
        max={Math.min(120, rows.length - 5)}
        apply={(k, n) => {
          setStrategy(k)
          plan(n)
          show(3)
        }}
      />
      {m && (
        <section className="sp-panel">
          <h3>Equal-budget comparison</h3>
          {comparison?.indices.length ? (
            <>
              <p>
                Each fit uses {budget} marks. Scores below use the same{' '}
                {comparison.indices.length} marks left out of all three fits.
                The unsampled RMS above uses every mark outside the selected
                plan.
              </p>
              <div className="sp-scroll">
                <table>
                  <thead>
                    <tr>
                      <th>Sampling plan</th>
                      <th>Shared RMS</th>
                      <th>95th percentile</th>
                    </tr>
                  </thead>
                  <tbody>
                    {comparison.scores.map((score) => (
                      <tr
                        key={score.strategy}
                        data-on={score.strategy === strategy}
                      >
                        <td>
                          <button
                            className="sp-link"
                            onClick={() => {
                              setStrategy(score.strategy)
                              show(3)
                            }}
                          >
                            {planNames[score.strategy]}
                          </button>
                        </td>
                        <td>{nm(score.rms!)}</td>
                        <td>{nm(score.p95!)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              {comparison.indices.length < 10 && (
                <p className="sp-warning">
                  Fewer than ten shared marks. Reduce the budget to compare on
                  more sites.
                </p>
              )}
            </>
          ) : (
            <p role="status">
              {comparison
                ? 'No common holdout. Lower the site budget.'
                : 'Some plans could not be fit. Check the geometry or lower the polynomial order.'}
            </p>
          )}
          <h3>Residual diagnostics</h3>
          <div className="sp-scroll">
            <table>
              <thead>
                <tr>
                  <th>Evaluation</th>
                  <th>Count</th>
                  <th>Median</th>
                  <th>RMS</th>
                  <th>95th percentile</th>
                  <th>Peak</th>
                </tr>
              </thead>
              <tbody>
                {[m.raw, m.fitted, m.blocked, m.planning, ...m.regions].map(
                  (r, i) => (
                    <tr key={i}>
                      <td>
                        {[
                          'Observed',
                          'Fit on all marks',
                          'Held-out sectors',
                          'Unsampled marks',
                        ][i] ??
                          (i - 4) * 60 -
                            180 +
                            '° to ' +
                            ((i - 4) * 60 - 120) +
                            '°'}
                      </td>
                      <td>
                        {i < 3
                          ? rows.length
                          : i === 3
                            ? rows.length - budget
                            : m.regions[i - 4].sites}
                      </td>
                      <td>{nm(r.median)}</td>
                      <td>{nm(r.rms)}</td>
                      <td>{nm(r.p95)}</td>
                      <td>{nm(r.peak)}</td>
                    </tr>
                  ),
                )}
              </tbody>
            </table>
          </div>
          <details>
            <summary>
              Fitted fields · {m.weights.filter((w) => w < 0.999).length} sites
              downweighted
            </summary>
            <p>
              Coefficients are in nm, with u = x / radius and v = y / radius.
              These describe measured displacement. The export retains
              residuals, weights and selected site indices.
            </p>
            <div className="sp-scroll">
              <table>
                <thead>
                  <tr>
                    <th>Term</th>
                    <th>All · X</th>
                    <th>All · Y</th>
                    <th>Sample · X</th>
                    <th>Sample · Y</th>
                  </tr>
                </thead>
                <tbody>
                  {m.coeff.x.map((v, i) => (
                    <tr key={i}>
                      <td>{terms[i]}</td>
                      {[
                        v,
                        m.coeff.y[i],
                        m.sparseCoefficients.x[i],
                        m.sparseCoefficients.y[i],
                      ].map((a, j) => (
                        <td key={j}>{a.toFixed(4)}</td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </details>
          <p className="sp-note">
            RMS uses both vector components. The robust estimator downweights
            extreme residuals during fitting, then evaluates all withheld marks
            at full weight. Repeated tuning on this wafer can bias the
            comparison. Validate on later wafers and lots. The simulation
            includes radial distortion, a local excursion, Gaussian noise and
            isolated large errors.
          </p>
        </section>
      )}
    </>
  )
}
