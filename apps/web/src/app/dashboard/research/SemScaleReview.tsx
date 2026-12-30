import React, { useMemo, useState } from 'react'
import { Export, Range, save } from './common'
import { StudyTable } from './StudyViewport'
import { original, measure, profileEdges, type SemAtlas } from './semModel'
import { compareCalibration } from './semCalibration'

const nm = (n: number) => n.toFixed(2)
export function SemScaleReview({ data }: { data: SemAtlas }) {
  const [opened, setOpened] = useState(false)
  const [cut, choose] = useState(50)
  const result = useMemo(() => {
    if (!opened) return null
    try {
      return compareCalibration(data, { original, measure, profileEdges })
    } catch {
      return null
    }
  }, [opened, data])
  return (
    <details
      onToggle={(e) => {
        if (e.currentTarget.open) setOpened(true)
      }}
    >
      <summary>Does the calibration change the linewidth ordering?</summary>
      {opened && !result && (
        <p role="alert" className="sp-warning">
          Check the scale marks and exposure data in the four source images.
        </p>
      )}
      {result && (
        <>
          <p>
            The same bright lines are measured using the image scale bar and an
            assumed pitch of 400 nm. Move the threshold to compare widths across
            the four Bath images. This comparison leaves the active image
            unchanged.
          </p>
          <div className="sp-fields">
            <Range
              label="Calibration comparison threshold"
              min={35}
              max={65}
              value={cut}
              change={choose}
              unit="%"
            />
            <Export
              label="Export calibration comparison"
              action={() =>
                save(
                  'SPECTRA-SEM-calibration.json',
                  JSON.stringify(result, null, 2),
                  'application/json',
                )
              }
            />
          </div>
          <StudyTable name="Linewidth by calibration">
            <table>
              <thead>
                <tr>
                  <th>Dose (mJ/cm²)</th>
                  <th>Reported (nm)</th>
                  <th>Scale bar (nm)</th>
                  <th>Assumed pitch (nm)</th>
                  <th>Change (nm)</th>
                  <th>Full range (nm)</th>
                </tr>
              </thead>
              <tbody>
                {result.frames.map((f) => {
                  const r = f.rows[cut - 35]
                  return (
                    <tr key={f.dose}>
                      <td>{f.dose}</td>
                      <td>{f.reportedNm}</td>
                      <td>{nm(r.ticksNm)}</td>
                      <td>{nm(r.nominalNm)}</td>
                      <td>{nm(r.changeNm)}</td>
                      <td>
                        {nm(f.all.min)} – {nm(f.all.max)}
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </StudyTable>
          <p>
            The full range includes both scales at every threshold from 35% to
            65%, in steps of one percentage point. Positive differences below
            mean the higher-dose image has narrower lines.
          </p>
          <StudyTable name="Linewidth differences at adjacent exposures">
            <table>
              <thead>
                <tr>
                  <th>Dose pair (mJ/cm²)</th>
                  <th>Narrower at higher dose</th>
                  <th>Smallest difference, same settings (nm)</th>
                  <th>Smallest difference, independent settings (nm)</th>
                </tr>
              </thead>
              <tbody>
                {result.adjacent.map((p) => (
                  <tr key={p.from}>
                    <td>
                      {p.from} → {p.to}
                    </td>
                    <td>
                      {p.narrower} / {p.settings}
                    </td>
                    <td>{nm(p.paired.min)}</td>
                    <td>{nm(p.independentMinNm)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </StudyTable>
          <p className="sp-note">
            The independent comparison allows a different threshold and scale
            for each image. All 62 settings reuse one frame per dose. These
            ranges describe analysis choices. They cannot establish process
            variability or resolve which scale is accurate.
          </p>
        </>
      )}
    </details>
  )
}
