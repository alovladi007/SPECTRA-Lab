import React, { useState, useMemo } from 'react'
import { StudyTable, useStudyWidth } from './StudyViewport'
import { Export, fmt, pct, save } from './common'
import { type SitePlan, type Order, design, fit } from './wafer'
import {
  type WaferStudy,
  plans,
  scenarios,
  budgets,
  trial,
  auditError,
  radius,
} from './waferStudy'

import { planNames, targetBudgets } from './planComparison'
export function OverlayStudy({
  study,
  order,
  robust,
  active,
  apply,
  max,
}: {
  study: WaferStudy
  order: Order
  robust: boolean
  active: SitePlan
  apply: (plan: SitePlan, budget: number) => void
  max: number
}) {
  const [scenario, choose] = useState(1),
    [budget, amount] = useState(36),
    [metric, setMetric] = useState<'rms' | 'p95' | 'peak95'>('rms')
  const [limit, setLimit] = useState('0.5')
  const [allFields, setAllFields] = useState(false)
  const target = Number(limit)
  const fields = allFields ? scenarios.map((_, i) => i) : [scenario]
  const screening =
    Number.isFinite(target) && target > 0
      ? plans.map((plan) =>
          targetBudgets(
            study.rows.filter(
              (r) =>
                r.plan === plan && r.order === order && r.robust === robust,
            ),
            metric,
            target,
            fields,
            budgets,
          ),
        )
      : null
  const results = study.rows.filter(
    (v) => v.order === order && v.robust === robust && v.scenario === scenario,
  )
  const rows = results
    .filter((v) => v.budget === budget)
    .sort((a, b) => a[metric] - b[metric])
  const selected = rows.find((r) => r.plan === active)!
  const { ref, width } = useStudyWidth(650)
  const maxError = Math.max(...results.map((r) => r[metric]))
  const x = (n: number) => 52 + ((width - 87) * (n - 14)) / 106,
    y = (v: number) => 225 - (192 * v) / maxError
  const modes = ['Affine', 'Quadratic', 'Cubic']
  const colors = ['#006d65', '#a24b12', '#5159a3']
  const labels = {
    rms: 'Mean RMS',
    p95: '95th percentile of RMS',
    peak95: '95th percentile of peak error',
  }
  const { sample, comparison } = useMemo(() => {
    const sample = trial(selected.worstSeed, scenario)
    const comparison = plans.map((plan) => {
      const selection = design(sample.rows, radius, order, budget, plan)
      const { coeff } = fit(
        selection.map((i) => sample.rows[i]),
        radius,
        order,
        robust,
      )
      return { plan, selection, coeff, ...auditError(sample.audit, coeff) }
    })
    return { sample, comparison }
  }, [selected.worstSeed, scenario, order, budget, robust])
  const replay = comparison.find((row) => row.plan === active)!
  function download() {
    save(
      'SPECTRA-overlay-simulation.json',
      JSON.stringify(
        {
          source:
            'Simulated 300 mm wafers only. Distances in mm, vectors in nm. No uploaded measurements.',
          scenario: scenarios[scenario],
          budget,
          order,
          robust,
          metric,
          active,
          budgetScreen: screening
            ? {
                targetNm: target,
                metric,
                scenarios: scenarios,
                fields,
                rule: 'Maximum of the selected scenario summaries at each tested budget. Sustained requires this budget and every larger tested budget to meet the inclusive target. No interpolation.',
                results: screening,
              }
            : null,
          seed: selected.worstSeed,
          note: 'Largest RMS replicate for the active design at these settings. All three plans use the same observations. Indices start at zero.',
          sample,
          comparison,
          study,
        },
        null,
        2,
      ),
      'application/json',
    )
  }
  return (
    <section className="sp-panel">
      <div className="sp-heading">
        <div>
          <h3>Sampling plans across simulated wafers</h3>
          <p>
            {fmt(study.n)} wafers per scenario · {study.sites} candidate marks ·{' '}
            {study.audit} separate audit sites
          </p>
        </div>
        <Export label="Export simulation study" action={download} />
      </div>
      <div className="sp-fields">
        <label>
          Simulated field
          <select value={scenario} onChange={(e) => choose(+e.target.value)}>
            {scenarios.map((s, i) => (
              <option key={s} value={i}>
                {s}
              </option>
            ))}
          </select>
        </label>
        <label>
          Study budget
          <select value={budget} onChange={(e) => amount(+e.target.value)}>
            {budgets.map((b) => (
              <option key={b} value={b}>
                {b} marks
              </option>
            ))}
          </select>
        </label>
        <label>
          Comparison metric
          <select
            value={metric}
            onChange={(e) => setMetric(e.target.value as typeof metric)}
          >
            {Object.entries(labels).map(([k, v]) => (
              <option key={k} value={k}>
                {v}
              </option>
            ))}
          </select>
        </label>
      </div>
      <p>
        {modes[order - 1]} ·{' '}
        {robust ? 'vector Huber' : 'ordinary least squares'} · {labels[metric]}{' '}
        in nm. Lower values indicate closer agreement with the simulated field.
        The order and estimator follow the controls above.
      </p>
      <div className="sp-legend">
        {plans.map((p, i) => (
          <b key={p} style={{ color: colors[i] }}>
            <svg width="21" height="10" aria-hidden="true">
              <line
                x1="0"
                y1="5"
                x2="18"
                y2="5"
                stroke="currentColor"
                strokeWidth="2"
                strokeDasharray={['', '7 3', '2 2'][i]}
              />
            </svg>
            {planNames[p]}
          </b>
        ))}
      </div>
      <svg
        ref={ref}
        viewBox={`0 0 ${width} 276`}
        className="sp-chart sp-study-plot"
        role="img"
        aria-label={
          labels[metric] + ' in nanometres by site budget and sampling plan'
        }
      >
        {[0, 0.25, 0.5, 0.75, 1].map((v) => (
          <g key={v}>
            <line
              x1="52"
              x2={width - 29}
              y1={y(v * maxError)}
              y2={y(v * maxError)}
              stroke="#dbe6ea"
            />
            <text x="44" y={y(v * maxError) + 4} textAnchor="end" fontSize="12">
              {(v * maxError).toFixed(2)}
            </text>
          </g>
        ))}
        {budgets
          .filter(
            (n) =>
              width >= 510 ||
              (width >= 330
                ? [14, 28, 48, 80, 100, 120]
                : [14, 36, 80, 120]
              ).includes(n),
          )
          .map((n) => (
            <text key={n} x={x(n)} y="245" textAnchor="middle" fontSize="11">
              {n}
            </text>
          ))}
        <text x={width / 2 + 8} y="266" textAnchor="middle" fontSize="12">
          Sampled marks
        </text>
        <text x="52" y="20" fontSize="12">
          Error (nm)
        </text>
        <line
          x1={x(budget)}
          x2={x(budget)}
          y1="33"
          y2="225"
          stroke="#8b99a7"
          strokeDasharray="4 4"
        />
        {plans.map((p, i) => {
          const series = results.filter((r) => r.plan === p)
          return (
            <g key={p} stroke={colors[i]} fill={colors[i]}>
              <polyline
                points={series
                  .map((r) => x(r.budget) + ',' + y(r[metric]))
                  .join(' ')}
                fill="none"
                strokeWidth="2"
                strokeDasharray={['', '7 3', '2 2'][i]}
              />
              {series.map((r) => (
                <circle
                  key={r.budget}
                  cx={x(r.budget)}
                  cy={y(r[metric])}
                  r={r.budget === budget ? 4 : 2}
                >
                  <title>
                    {planNames[p]} · {r.budget} marks · {r[metric].toFixed(4)}{' '}
                    nm
                  </title>
                </circle>
              ))}
            </g>
          )
        })}
      </svg>
      <StudyTable name="Simulated wafer results">
        <table>
          <thead>
            <tr>
              <th>Plan</th>
              <th>{labels[metric]} (nm)</th>
              <th>Mean RMS change (nm)</th>
              <th>Lower RMS than D-optimal</th>
              <th>Current wafer</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.plan} data-on={r.plan === active}>
                <td>{planNames[r.plan]}</td>
                <td>{r[metric].toFixed(4)}</td>
                <td>
                  {r.plan === 'information'
                    ? 'Reference'
                    : r.delta.toFixed(4) + ' ± ' + r.mcSE.toFixed(4)}
                </td>
                <td>
                  {r.plan === 'information' ? '—' : pct(r.beat / study.n, 1)}
                </td>
                <td>
                  <button
                    className="sp-link"
                    disabled={budget > max}
                    onClick={() => apply(r.plan, budget)}
                  >
                    Use {planNames[r.plan]}
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </StudyTable>
      <p>
        {budget > max
          ? 'Choose a smaller budget to apply a plan to the current grid.'
          : 'Apply a plan to change the sampling method and budget above. The current measurements stay in place.'}{' '}
        The paired RMS change is relative to D-optimal, with one Monte Carlo
        standard error.
      </p>
      <h3>How many marks meet an error target?</h3>
      <div className="sp-fields">
        <label>
          Error target (nm)
          <input
            type="number"
            min="0"
            step="any"
            value={limit}
            onChange={(e) => setLimit(e.target.value)}
            aria-invalid={!screening}
          />
        </label>
        <label>
          <input
            type="checkbox"
            checked={allFields}
            onChange={(e) => setAllFields(e.target.checked)}
          />
          Require all simulated fields to meet the target
        </label>
      </div>
      {screening ? (
        <>
          <p>
            {labels[metric]} ·{' '}
            {allFields
              ? 'largest value across four scenarios'
              : scenarios[scenario]}
            . The first qualifying budget can be followed by a worse result. The
            sustained budget meets the target at that mark count and every
            larger tested count.
          </p>
          <StudyTable name="Wafer error targets">
            <table>
              <thead>
                <tr>
                  <th>Plan</th>
                  <th>First (marks)</th>
                  <th>Sustained (marks)</th>
                  <th>At {budget} marks (nm)</th>
                </tr>
              </thead>
              <tbody>
                {screening.map((r) => {
                  const point = r.series.find((v) => v.budget === budget)!
                  return (
                    <tr key={r.plan} data-on={r.plan === active}>
                      <td>{planNames[r.plan]}</td>
                      {[r.first, r.sustained].map((n, j) => (
                        <td key={j}>
                          {n === null ? (
                            'None'
                          ) : (
                            <button
                              className="sp-link"
                              aria-label={
                                planNames[r.plan] +
                                (j ? ' sustained' : ' first') +
                                ' budget, ' +
                                n +
                                ' marks'
                              }
                              onClick={() => amount(n)}
                            >
                              {n}
                            </button>
                          )}
                        </td>
                      ))}
                      <td>
                        {point.error.toFixed(5)} ·{' '}
                        {point.meets ? 'Meets' : 'Exceeds'}
                        {allFields
                          ? ' · ' + scenarios[point.limitingScenario]
                          : ''}
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </StudyTable>
          <p className="sp-note">
            Select a mark count to change the simulation budget only. The test
            uses unrounded values at the nine sampled budgets. No interpolation
            or production guarantee is implied.
          </p>
        </>
      ) : (
        <p role="alert">Enter a positive error target in nm.</p>
      )}
      <h3>Replay the largest RMS for {planNames[active]}</h3>
      <p>
        Seed {selected.worstSeed} gave this plan its largest audit RMS at the
        selected budget. All plans below use that same simulated wafer. Use the
        averages above for comparisons across wafers.
      </p>
      {Math.abs(replay.rms - selected.worst) > 1e-7 && (
        <p role="alert">
          Replay disagrees with the archived value. Verify the study before
          relying on the results.
        </p>
      )}
      <StudyTable name="Largest error replay">
        <table>
          <thead>
            <tr>
              <th>Plan</th>
              <th>Audit RMS (nm)</th>
              <th>Peak (nm)</th>
            </tr>
          </thead>
          <tbody>
            {comparison.map((r) => (
              <tr key={r.plan} data-on={r.plan === active}>
                <td>{planNames[r.plan]}</td>
                <td>{r.rms.toFixed(4)}</td>
                <td>{r.peak.toFixed(4)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </StudyTable>
      <details>
        <summary>How are the wafers generated and scored?</summary>
        <p>
          The simulated 300 mm wafers contain a smooth cubic field and 0.28 nm
          Gaussian measurement noise per axis. Each scenario changes one
          assumption. Local excursions add a randomly located bump of 2–4 nm.
          Edge noise increases with the fourth power of radius. Mark errors add
          a (+6, −5) nm offset at about 3.5% of observations.
        </p>
        <p>
          All methods start with the same information-based anchors. Space
          filling then adds the farthest available mark from the selected set.
          Alternating switches between that rule and D-optimal selection. No
          selection reads the displacement values.
        </p>
        <p>
          All plans see the same simulated observations. Audit sites lie half a
          grid step away in both directions and use the underlying noiseless
          field. The export replays the highest RMS wafer for the active plan at
          this study budget. These simulations do not estimate production
          performance or include uploaded files.
        </p>
      </details>
    </section>
  )
}
