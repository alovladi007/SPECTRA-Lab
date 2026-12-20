import React, { useState } from 'react'
import { Export, Stat, fmt, pct, save } from './common'
import { StudyTable, useStudyWidth } from './StudyViewport'
import type { PhaseTransferData } from './PhaseTransfer'
import {
  join,
  predictors,
  names,
  table,
  type Calibration,
  type Predictor,
} from './phaseCalibrationModel'

const f = (v: number) => (Math.abs(v) < 0.000005 ? 0 : v).toFixed(5)
const points = (v: number) => (100 * v).toFixed(2) + ' pp'

export function PhaseCalibration({
  fit,
  study,
}: {
  fit: Calibration
  study: PhaseTransferData
}) {
  const [windowSize, choose] = useState(25)
  const [key, select] = useState<Predictor>('model')
  const { ref, width } = useStudyWidth(720)
  let cells: ReturnType<typeof join>
  try {
    cells = join(fit, study)
  } catch {
    return <p role="alert">Calibration and transfer records do not match.</p>
  }
  const cell = cells.find((c) => c.window === windowSize)!
  const base = cell.base[key],
    m = cell.adjusted[key]
  const observed = m.positive / m.n
  const chart = cells.map((c) => {
    const a = c.adjusted[key],
      b = c.base[key]
    const rate = a.positive / a.n
    return {
      window: c.window,
      rate,
      before: b.mean - rate,
      after: a.mean - rate,
    }
  })
  const limit = Math.max(
    0.05,
    ...chart.flatMap((c) => [Math.abs(c.before), Math.abs(c.after)]),
  )
  const bound = Math.ceil(20 * limit) / 20
  const x = (v: number) => 38 + ((width - 58) * (v / bound + 1)) / 2
  const download = () =>
    save(
      'SPECTRA-phase-calibration.csv',
      table(fit, study, windowSize, key),
      'text/csv;charset=utf-8',
    )
  return (
    <>
      <div className="sp-heading">
        <div>
          <h2>Calibration</h2>
          <p>
            Can training data at a new window correct the average conflict
            prediction?
          </p>
        </div>
        <Export label="Export calibration CSV" action={download} />
      </div>
      <section className="sp-panel">
        <h3>Compare predicted and observed conflicts</h3>
        <p>
          Use the all-eligible test cohort at each window. Adjust only the
          intercept using labeled training compositions at that window. The
          order of predictions stays the same. This exploratory comparison
          follows the frozen model study.
        </p>
        <div className="sp-fields">
          <label>
            Calibration window
            <select
              value={windowSize}
              onChange={(e) => choose(+e.target.value)}
            >
              {cells.map((c) => (
                <option key={c.window} value={c.window}>
                  {c.window} meV/atom
                </option>
              ))}
            </select>
          </label>
          <label>
            Calibration predictor
            <select
              value={key}
              onChange={(e) => select(e.target.value as Predictor)}
            >
              {predictors.map((k) => (
                <option key={k} value={k}>
                  {names[k]}
                </option>
              ))}
            </select>
          </label>
        </div>
        <div className="sp-stats" aria-live="polite">
          <Stat
            label="Observed"
            value={pct(observed)}
            detail={fmt(m.positive) + ' of ' + fmt(m.n)}
          />
          <Stat
            label="Frozen mean"
            value={pct(base.mean)}
            detail={points(base.mean - observed) + ' error'}
          />
          <Stat
            label="Adjusted mean"
            value={pct(m.mean)}
            detail={points(m.mean - observed) + ' error'}
          />
        </div>
        <p>
          {fmt(cell.training.positive)} of {fmt(cell.training.n)} training
          compositions had a conflict. The fitted change in log odds is{' '}
          <strong>{f(m.offset)}</strong>. Positive error means the predictor
          overestimates conflicts. Errors are in percentage points (pp).
        </p>
        <StudyTable name="Calibration errors">
          <table>
            <thead>
              <tr>
                <th>{names[key]}</th>
                <th>Brier</th>
                <th>Log loss</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>Frozen</td>
                <td>{f(base.brier)}</td>
                <td>{f(base.logLoss)}</td>
              </tr>
              <tr>
                <td>Adjusted</td>
                <td>{f(m.brier)}</td>
                <td>{f(m.logLoss)}</td>
              </tr>
            </tbody>
          </table>
        </StudyTable>
      </section>
      <section className="sp-panel">
        <h3>Mean prediction error by window</h3>
        <p>
          Squares show frozen predictions. Circles show adjusted predictions.
          The vertical line marks zero error. Window labels are in meV/atom.
        </p>
        <svg
          ref={ref}
          style={{ width: '100%', maxWidth: 720, display: 'block' }}
          role="img"
          aria-label={
            'Mean error by window for ' +
            names[key] +
            '. See the table for exact values.'
          }
          viewBox={'0 0 ' + width + ' 256'}
        >
          {[-bound, 0, bound].map((t) => (
            <g key={t}>
              <line
                x1={x(t)}
                x2={x(t)}
                y1={23}
                y2={248}
                stroke={t === 0 ? '#496074' : '#dbe4e9'}
                strokeDasharray={t === 0 ? '4 3' : undefined}
              />
              <text
                x={x(t)}
                y={15}
                textAnchor="middle"
                fontSize={11}
                fill="#496074"
              >
                {Math.round(t * 100)}
              </text>
            </g>
          ))}
          {chart.map((c, i) => (
            <g key={c.window} transform={'translate(0 ' + (37 + 28 * i) + ')'}>
              <title>
                {c.window +
                  ' meV/atom, ' +
                  points(c.before) +
                  ' frozen, ' +
                  points(c.after) +
                  ' adjusted'}
              </title>
              {c.window === windowSize && (
                <rect
                  x={0}
                  y={-12}
                  width={width}
                  height={24}
                  rx={4}
                  fill="#00756c"
                  opacity={0.09}
                />
              )}
              <text
                x={27}
                y={4}
                textAnchor="end"
                fontSize={11}
                fontWeight={c.window === windowSize ? 700 : 400}
                fill="#112942"
              >
                {c.window}
              </text>
              <line
                x1={x(c.before)}
                x2={x(c.after)}
                y1={0}
                y2={0}
                stroke="#78909d"
                strokeWidth={2}
              />
              <rect
                x={x(c.before) - 6}
                y={-6}
                width={12}
                height={12}
                fill="#ab501c"
              />
              <circle
                cx={x(c.after)}
                cy={0}
                r={4.5}
                fill="#00756c"
                stroke="white"
                strokeWidth={1.5}
              />
            </g>
          ))}
        </svg>
        <StudyTable name="Prediction bias by window">
          <table>
            <thead>
              <tr>
                <th>meV/atom</th>
                <th>Observed</th>
                <th>Frozen error</th>
                <th>Adjusted error</th>
              </tr>
            </thead>
            <tbody>
              {chart.map((c) => (
                <tr key={c.window}>
                  <td>
                    {c.window === windowSize ? (
                      <strong>{c.window} · selected</strong>
                    ) : (
                      c.window
                    )}
                  </td>
                  <td>{pct(c.rate)}</td>
                  <td>{points(c.before)}</td>
                  <td>{points(c.after)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </StudyTable>
      </section>
      <section className="sp-panel">
        <h3>Adjusted anchor model at {windowSize} meV/atom</h3>
        <p>
          Both comparisons always evaluate the adjusted anchor model. Positive
          gain means it has lower Brier error than the named comparator.
        </p>
        <StudyTable name="Paired calibration comparisons">
          <table>
            <thead>
              <tr>
                <th>Comparator</th>
                <th>Gain</th>
                <th>95% interval</th>
              </tr>
            </thead>
            <tbody>
              {[cell.versusFrozen, cell.versusSpaceGroup].map((g, i) => (
                <tr key={i}>
                  <td>{i ? 'Adjusted space group' : 'Frozen anchor'}</td>
                  <td>{f(g[0])}</td>
                  <td>
                    {f(g[1])} to {f(g[2])}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </StudyTable>
        <p className="sp-note">
          Each interval uses 2,000 resamples of whole test element sets and
          holds the fitted offsets fixed. A small average error can hide large
          errors within subgroups. These windows overlap and the original test
          outcomes were already known.
        </p>
        <p className="sp-note">
          The CSV contains all 24 comparisons of frozen and adjusted
          predictions. One row marks the current selection.
        </p>
        <p className="sp-note">{fit.credit}</p>
      </section>
    </>
  )
}
