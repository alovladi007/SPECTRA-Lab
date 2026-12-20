import React, { useMemo, useState } from 'react'
import { compareSplits, summarizeSplits, type AuditMetric } from './waferAudit'
import { design, fit, type Mark, type Order } from './wafer'
import { plans } from './waferStudy'
import { planNames } from './planComparison'
import { Export, save } from './common'
import { StudyTable } from './StudyViewport'

export function SplitComparison({
  rows,
  radius,
  order,
  robust,
  budget,
  metric,
  label,
  source,
}: {
  rows: Mark[]
  radius: number
  order: Order
  robust: boolean
  budget: number
  metric: AuditMetric
  label: string
  source: string
}) {
  const [open, setOpen] = useState(false)
  const comparison = useMemo(() => {
    if (!open) return null
    try {
      return compareSplits(rows, radius, order, robust, budget, plans, {
        design,
        fit,
      })
    } catch (e) {
      return e instanceof Error ? e.message : 'Unable to compare splits.'
    }
  }, [open, rows, radius, order, robust, budget])
  const scores =
    comparison && typeof comparison !== 'string'
      ? summarizeSplits(comparison, metric)
      : null
  return (
    <details onToggle={(e) => setOpen(e.currentTarget.open)}>
      <summary>Compare all five audit splits</summary>
      {typeof comparison === 'string' && (
        <p role="alert" className="sp-warning">
          {comparison}
        </p>
      )}
      {scores && comparison && typeof comparison !== 'string' && (
        <>
          <div className="sp-heading">
            <h4>
              {label} · {budget} fit marks
            </h4>
            <Export
              label="Export split comparison"
              action={() =>
                save(
                  'SPECTRA-wafer-splits.json',
                  JSON.stringify(
                    {
                      version: 1,
                      source,
                      units: {
                        positions: 'mm',
                        radius: 'mm',
                        vectors: 'nm',
                        coefficients: 'nm',
                        errors: 'nm',
                      },
                      method:
                        'Each split has equal weight. Each tied minimum counts as a win. Indices start at zero. Overlap counts refer to the reserved sets in split order.',
                      rows,
                      ...comparison,
                      ...scores,
                    },
                    null,
                    2,
                  ),
                  'application/json',
                )
              }
            />
          </div>
          <StudyTable name="Errors across audit splits">
            <table>
              <thead>
                <tr>
                  <th>Plan</th>
                  <th>Mean (nm)</th>
                  <th>Range (nm)</th>
                  <th>Lowest error</th>
                  {comparison.splits.map((s, i) => (
                    <th key={s.seed}>Split {i + 1} (nm)</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {scores.summary.map((r) => (
                  <tr key={r.strategy}>
                    <td>{planNames[r.strategy]}</td>
                    <td>{r.mean.toFixed(4)}</td>
                    <td>
                      {r.min.toFixed(4)} to {r.max.toFixed(4)}
                    </td>
                    <td>
                      {r.wins} / {comparison.splits.length}
                    </td>
                    {r.errors.map((value, i) => (
                      <td key={comparison.splits[i].seed}>
                        {value.toFixed(4)}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </StudyTable>
          <p className="sp-note">
            {comparison.unique} distinct marks were reserved across five splits
            of this wafer. Pairs of splits share {scores.leastShared} to{' '}
            {scores.mostShared} reserved marks. Each split has equal weight.
            Exact ties count for each plan. Confirm the chosen plan on later
            wafers.
          </p>
          <p className="sp-note">
            The comparison export includes this wafer’s measurements, all 15
            fits and the overlap counts.
          </p>
        </>
      )}
    </details>
  )
}
