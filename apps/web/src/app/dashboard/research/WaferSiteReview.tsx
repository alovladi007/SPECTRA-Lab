import React, { useState } from 'react'
import { StudyTable } from './StudyViewport'
import type { siteResiduals } from './waferResiduals'

type Profile = NonNullable<ReturnType<typeof siteResiduals>>
const modes = { transfer: 'Frozen', refit: 'Refit' }
const measures = {
  totalRms: 'Total RMS',
  meanMagnitude: 'Mean vector length',
  variationRms: 'Variation across wafers',
}
const nm = (v: number) => v.toFixed(4)

export function WaferSiteReview({ profile }: { profile: Profile }) {
  const [mode, choose] = useState<keyof typeof modes>('refit')
  const [metric, rank] = useState<keyof typeof measures>('totalRms')
  const ordered = [...profile[mode].sites].sort(
    (a, b) => b[metric] - a[metric] || a.index - b.index,
  )
  return (
    <details>
      <summary>Compare residuals at the same marks across wafers</summary>
      <p>
        Compare the same {profile.marks} positions on {profile.wafers} later
        wafers. At each mark, the mean vector captures the average signed
        offset. Variation is the RMS distance from that vector.
      </p>
      <StudyTable name="Residual components across later wafers">
        <table>
          <thead>
            <tr>
              <th>Model</th>
              <th>Total RMS (nm)</th>
              <th>Mean vectors, RMS (nm)</th>
              <th>Variation, RMS (nm)</th>
            </tr>
          </thead>
          <tbody>
            {(['transfer', 'refit'] as const).map((key) => (
              <tr key={key} data-on={mode === key}>
                <td>{modes[key]}</td>
                <td>{nm(profile[key].totalRms)}</td>
                <td>{nm(profile[key].meanVectorRms)}</td>
                <td>{nm(profile[key].variationRms)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </StudyTable>
      <div className="sp-fields">
        <label>
          Residual model
          <select
            value={mode}
            onChange={(e) => choose(e.target.value as keyof typeof modes)}
          >
            {Object.entries(modes).map(([key, label]) => (
              <option key={key} value={key}>
                {label}
              </option>
            ))}
          </select>
        </label>
        <label>
          Rank reserved marks by
          <select
            value={metric}
            onChange={(e) => rank(e.target.value as keyof typeof measures)}
          >
            {Object.entries(measures).map(([key, label]) => (
              <option key={key} value={key}>
                {label}
              </option>
            ))}
          </select>
        </label>
      </div>
      <p>
        Largest {Math.min(10, profile.marks)} values for the selected measure.
        The confirmation export includes every reserved mark for both models.
      </p>
      <StudyTable name="Largest reserved-site errors">
        <table>
          <thead>
            <tr>
              <th>x, y (mm)</th>
              <th>Mean Δx (nm)</th>
              <th>Mean Δy (nm)</th>
              <th>Mean vector length (nm)</th>
              <th>Variation (nm)</th>
              <th>Total RMS (nm)</th>
            </tr>
          </thead>
          <tbody>
            {ordered.slice(0, 10).map((r) => (
              <tr key={r.index}>
                <td>
                  {r.x}, {r.y}
                </td>
                <td>{nm(r.meanX)}</td>
                <td>{nm(r.meanY)}</td>
                <td>{nm(r.meanMagnitude)}</td>
                <td>{nm(r.variationRms)}</td>
                <td>{nm(r.totalRms)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </StudyTable>
      <p className="sp-note">
        Squared total RMS equals the sum of the squared components before
        rounding. All wafers and positions carry equal weight. A consistent
        offset in this batch may reflect processing, measurement or fitting
        effects. These data alone cannot separate them.
      </p>
    </details>
  )
}
