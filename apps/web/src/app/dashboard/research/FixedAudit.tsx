import React, { useEffect, useMemo, useState } from 'react'
import { fixedAudit, auditSeeds, type LockedPlan } from './waferAudit'
import { SplitComparison } from './SplitComparison'
import { design, fit, terms, type Mark, type Order } from './wafer'
import { plans, budgets } from './waferStudy'
import { planNames } from './planComparison'
import { WaferConfirmation } from './WaferConfirmation'
import { StudyTable } from './StudyViewport'
import { Export, save } from './common'

export function FixedAudit({
  rows,
  radius,
  order,
  robust,
  source,
  initialPlan,
}: {
  initialPlan?: LockedPlan
  rows: Mark[]
  radius: number
  order: Order
  robust: boolean
  source: string
}) {
  // Seed the confirmation on its first mount only. Revisiting the restored
  // budget or split after an edit must never silently re-lock the plan.
  const [pending, setPending] = useState(initialPlan)
  useEffect(() => {
    if (pending) setPending(undefined)
  }, [pending])
  const [seed, setSeed] = useState(initialPlan?.seed ?? 413)
  const [metric, setMetric] = useState<'rms' | 'p95' | 'peak'>('rms')
  const [size, choose] = useState(initialPlan?.budget ?? 36)
  const [enabled, run] = useState(!!initialPlan)
  const outcome = useMemo(() => {
    if (!enabled) return null
    try {
      return fixedAudit(rows, radius, order, robust, seed, plans, budgets, {
        design,
        fit,
      })
    } catch (e) {
      return e instanceof Error ? e.message : 'Unable to evaluate the wafer.'
    }
  }, [rows, radius, order, robust, seed, enabled])
  const report = typeof outcome === 'string' ? null : outcome
  const current = report?.sizes.includes(size) ? size : report?.sizes[0]
  const labels = {
    rms: 'Vector RMS',
    p95: '95th percentile',
    peak: 'Peak error',
  }
  return (
    <>
      <section className="sp-panel">
        <div className="sp-heading">
          <div>
            <h3>Compare budgets on fixed audit marks</h3>
            <p>
              {source} ·{' '}
              {order === 1 ? 'Affine' : order === 2 ? 'Quadratic' : 'Cubic'} ·{' '}
              {robust ? 'Vector Huber' : 'Ordinary least squares'}
            </p>
          </div>
          {report && (
            <Export
              label="Export fixed audit"
              action={() =>
                save(
                  'SPECTRA-fixed-wafer-audit.json',
                  JSON.stringify(
                    {
                      source,
                      units: {
                        radius: 'mm',
                        positions: 'mm',
                        vectors: 'nm',
                        coefficients: 'nm',
                      },
                      protocol:
                        'Fixed spatial audit v1. Indices start at zero. Order by x then y. Fisher-Yates within six 60-degree sectors from -180 degrees. LCG 1664525, 1013904223 modulo 2^32. Reserve max(1, round(count/5)) in each. Residual = observed minus fitted. Percentiles use nearest rank.',
                      coordinates: 'u = x/radius, v = y/radius',
                      terms: terms.slice(0, report.results[0].coeff.x.length),
                      metric,
                      selectedBudget: current,
                      rows,
                      ...report,
                    },
                    null,
                    2,
                  ),
                  'application/json',
                )
              }
            />
          )}
        </div>
        <p>
          Reserve about 20% of this wafer’s marks in each of six angular sectors
          before choosing sites. Every plan and budget is scored on the same
          reserved measurements. This comparison leaves your current sampling
          plan unchanged.
        </p>
        {!enabled && (
          <button className="sp-action" onClick={() => run(true)}>
            Run fixed audit
          </button>
        )}
        {typeof outcome === 'string' && <p role="alert">{outcome}</p>}
        {report && (
          <>
            <div className="sp-fields">
              <label>
                Audit split
                <select value={seed} onChange={(e) => setSeed(+e.target.value)}>
                  {auditSeeds.map((v, i) => (
                    <option key={v} value={v}>
                      {i + 1} · seed {v}
                    </option>
                  ))}
                </select>
              </label>
              <label>
                Audit metric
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
              {report.audit.length} reserved marks · {report.candidates.length}{' '}
              candidates. Select a count to inspect signed residuals. Errors
              include measurement noise.
            </p>
            <StudyTable name="Fixed audit by mark count">
              <table>
                <thead>
                  <tr>
                    <th>Marks</th>
                    {plans.map((k) => (
                      <th key={k}>{planNames[k]} (nm)</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {report.sizes.map((n) => (
                    <tr key={n} data-on={n === current}>
                      <td>
                        <button
                          className="sp-link"
                          aria-label={'Inspect audit at ' + n + ' marks'}
                          aria-pressed={current === n}
                          onClick={() => choose(n)}
                        >
                          {n}
                        </button>
                      </td>
                      {report.results
                        .filter((r) => r.budget === n)
                        .map((r) => (
                          <td key={r.strategy}>{r[metric].toFixed(4)}</td>
                        ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </StudyTable>
            <h4>Residuals at {current} marks</h4>
            <StudyTable name="Fixed audit residuals">
              <table>
                <thead>
                  <tr>
                    <th>Plan</th>
                    <th>Mean X (nm)</th>
                    <th>Mean Y (nm)</th>
                    <th>Largest sector RMS (nm)</th>
                    <th>Sector marks</th>
                  </tr>
                </thead>
                <tbody>
                  {report.results
                    .filter((r) => r.budget === current)
                    .map((r) => {
                      const worst = r.sectors.reduce((a, b) =>
                        a.rms >= b.rms ? a : b,
                      )
                      return (
                        <tr key={r.strategy}>
                          <td>{planNames[r.strategy]}</td>
                          <td>{r.biasX.toFixed(4)}</td>
                          <td>{r.biasY.toFixed(4)}</td>
                          <td>
                            {worst.rms.toFixed(4)} · {worst.sector * 60 - 180}°
                            to {worst.sector * 60 - 120}°
                          </td>
                          <td>{worst.n}</td>
                        </tr>
                      )
                    })}
                </tbody>
              </table>
            </StudyTable>
            <p className="sp-note">
              Residuals are observed minus fitted displacement. Use other splits
              to check sensitivity. Splits can overlap. Choosing a plan on these
              results requires confirmation on later wafers. The audit export
              includes this wafer’s measurements and every fit.
            </p>
            {current && (
              <SplitComparison
                rows={rows}
                radius={radius}
                order={order}
                robust={robust}
                budget={current}
                metric={metric}
                label={labels[metric]}
                source={source}
              />
            )}
          </>
        )}
      </section>
      {report && current && (
        <WaferConfirmation
          initialPlan={pending}
          key={[radius, order, robust, seed, current].join('/')}
          rows={rows}
          report={report}
          budget={current}
          source={source}
        />
      )}
    </>
  )
}
