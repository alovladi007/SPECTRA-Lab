import React, { useState } from 'react'
import { cropSensitivity, trimSizes, type AuditRow } from './semSensitivity'
import { StudyTable } from './StudyViewport'

export function SemCropComparison({ rows }: { rows: AuditRow[] }) {
  const [index, select] = useState(2)
  let frames
  try {
    frames = cropSensitivity(rows)
  } catch {
    return (
      <p role="alert" className="sp-warning">
        Check the sensitivity sweep before comparing crops.
      </p>
    )
  }
  return (
    <details>
      <summary>Does trimming change the conclusion?</summary>
      <p>
        Each cell counts settings where the quadratic prediction reduced
        held-out error. The same threshold and pooling length are compared
        across all five crops. An unavailable result is excluded from that
        column.
      </p>
      <StudyTable name="Positive held-out reductions by crop">
        <table>
          <thead>
            <tr>
              <th>mJ/cm²</th>
              {trimSizes.map((t) => (
                <th key={t}>{t ? t + ' px' : 'Full'}</th>
              ))}
              <th>All five</th>
            </tr>
          </thead>
          <tbody>
            {frames.map((f) => (
              <tr key={f.dose}>
                <td>{f.dose}</td>
                {f.counts.map((r) => (
                  <td key={r.trim}>
                    {r.n ? r.positive + ' / ' + r.n : 'Unavailable'}
                  </td>
                ))}
                <td>
                  {f.complete
                    ? f.positiveAll + ' / ' + f.complete
                    : 'Unavailable'}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </StudyTable>
      <div className="sp-fields">
        <label>
          Compare with full field
          <select
            value={index}
            onChange={(e) => select(Number(e.target.value))}
          >
            {trimSizes.slice(1).map((size, i) => (
              <option key={size} value={i + 1}>
                {size} px from each end
              </option>
            ))}
          </select>
        </label>
      </div>
      <StudyTable name="Paired changes in held-out reduction">
        <table>
          <thead>
            <tr>
              <th>mJ/cm²</th>
              <th>Paired settings</th>
              <th>Gained improvement</th>
              <th>Lost improvement</th>
              <th>Median change (pp)</th>
            </tr>
          </thead>
          <tbody>
            {frames.map((f) => {
              const c = f.counts[index]
              return (
                <tr key={f.dose}>
                  <td>{f.dose}</td>
                  <td>{c.n}</td>
                  <td>{c.gained}</td>
                  <td>{c.lost}</td>
                  <td>
                    {c.medianChange === null
                      ? 'Unavailable'
                      : (100 * c.medianChange).toFixed(2)}
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </StudyTable>
      <p className="sp-note">
        Change is trimmed minus full-field reduction in percentage points (pp).
        A gain crosses from zero or worse to positive. A loss crosses the other
        way. The final column of the first table counts settings with
        improvement at all five crops, using only complete comparisons.
      </p>
      <p className="sp-note">
        Each dose has one image. These settings reuse its pixels. The tables use
        the archived bright-line sweep and leave the open measurement unchanged.
      </p>
    </details>
  )
}
