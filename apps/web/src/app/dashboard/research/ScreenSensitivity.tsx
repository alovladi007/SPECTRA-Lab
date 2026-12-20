import React from 'react'
import type { Sensitivity } from './crystalSelection'
import { Export, fmt } from './common'
import { StudyTable } from './StudyViewport'

const labels = {
  gap_min: 'Minimum gap',
  gap_max: 'Maximum gap',
  direct_margin: 'Direct − fundamental',
  max_hull: 'Maximum hull',
}

export function ScreenSensitivity({
  report,
  download,
}: {
  report: Sensitivity
  download: () => void
}) {
  const { baseline, always, any, changes } = report
  return (
    <>
      <p role="status">
        {fmt(always.calculations)} of {fmt(baseline.calculations)} calculations
        pass every one-step check, covering {fmt(always.compositions)} reduced
        compositions. {fmt(any.calculations)} pass at least one setting,
        including the current screen.
      </p>
      <StudyTable name="One-step crystal screening changes">
        <table>
          <thead>
            <tr>
              <th>Slider</th>
              <th>Test value</th>
              <th>Gained</th>
              <th>Lost</th>
              <th>Matches</th>
              <th>Compositions</th>
            </tr>
          </thead>
          <tbody>
            {changes.map(
              ({ field, value, gained, lost, calculations, compositions }) => (
                <tr key={field + value}>
                  <td>{labels[field]}</td>
                  <td>
                    {field === 'max_hull' || field === 'direct_margin'
                      ? Math.round(value * 1000) +
                        (field === 'max_hull' ? ' meV/atom' : ' meV')
                      : value.toFixed(2) + ' eV'}
                  </td>
                  <td>{fmt(gained)}</td>
                  <td>{fmt(lost)}</td>
                  <td>{fmt(calculations)}</td>
                  <td>{fmt(compositions)}</td>
                </tr>
              ),
            )}
          </tbody>
        </table>
      </StudyTable>
      <p className="sp-note">
        Each row moves one slider by one allowed step. All other filters stay
        fixed. This measures sensitivity to the chosen cutoffs. It cannot
        establish experimental stability. The export includes all current
        matches and the IDs that passed every check.
      </p>
      <Export label="Export sensitivity" action={download} />
    </>
  )
}
