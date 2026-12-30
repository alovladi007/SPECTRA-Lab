import React, { useMemo, useState } from 'react'
import { planGeometry } from './wafer'
import type { LockedPlan } from './waferAudit'
import { StudyTable } from './StudyViewport'
import { Export, save } from './common'

const factor = (n: number) => n.toFixed(4) + '×'
export function PlanDiagnostics({
  plan,
  digest,
}: {
  plan: LockedPlan
  digest?: string
}) {
  const [opened, open] = useState(false)
  const result = useMemo(() => {
    if (!opened) return null
    try {
      const { training, reserved, radius, order } = plan
      return planGeometry(training, reserved, radius, order)
    } catch {
      return null
    }
  }, [plan, opened])
  const ranked = useMemo(
    () =>
      result &&
      [...result.omissions].sort(
        (a, b) =>
          (b.after?.pooled ?? Infinity) - (a.after?.pooled ?? Infinity) ||
          a.index - b.index,
      ),
    [result],
  )
  return (
    <details
      onToggle={(e) => {
        if (e.currentTarget.open) open(true)
      }}
    >
      <summary>How much does each fit mark affect precision?</summary>
      {opened && !result && (
        <p role="alert">
          Cannot resolve the equal-weight design. Check the span of the fit
          marks.
        </p>
      )}
      {result && ranked && (
        <>
          <p>
            With all {ranked.length} fit marks, the RMS prediction noise factor
            across {result.sites.length} reserved marks is{' '}
            <strong>{factor(result.full.pooled)}</strong>. The largest factor is{' '}
            <strong>{factor(result.full.peak)}</strong>.
          </p>
          <p>
            Multiply a factor by the standard deviation of one measured
            component to estimate the noise it contributes to that predicted
            component. This calculation assumes independent errors with equal
            variance across fit marks.
          </p>
          <StudyTable name="Single fit mark omissions">
            <table>
              <thead>
                <tr>
                  <th>Omitted x, y (mm)</th>
                  <th>RMS factor</th>
                  <th>Peak factor</th>
                  <th>RMS increase</th>
                </tr>
              </thead>
              <tbody>
                {ranked.slice(0, 5).map((r) => (
                  <tr key={r.index}>
                    <td>
                      {r.x}, {r.y}
                    </td>
                    {r.after ? (
                      <>
                        <td>{factor(r.after.pooled)}</td>
                        <td>{factor(r.after.peak)}</td>
                        <td>
                          {(
                            100 *
                            (r.after.pooled / result.full.pooled - 1)
                          ).toFixed(2)}
                          %
                        </td>
                      </>
                    ) : (
                      <td colSpan={3}>Insufficient spatial coverage</td>
                    )}
                  </tr>
                ))}
              </tbody>
            </table>
          </StudyTable>
          <p>
            The table shows the five largest effects of removing one fit mark.{' '}
            {ranked.filter((r) => !r.after).length} of {ranked.length} omissions
            fail the spatial coverage check. The locked plan still requires
            every listed mark.
          </p>
          <p className="sp-note">
            This geometry check uses equal weights even for a robust plan. It
            excludes model bias, reserved-mark noise and correlations. It uses
            no measured offsets or later wafer data.
          </p>
          {digest && (
            <Export
              label="Export plan geometry"
              action={() =>
                save(
                  'SPECTRA-wafer-geometry.json',
                  JSON.stringify({ planSha256: digest, ...result }, null, 2),
                  'application/json',
                )
              }
            />
          )}
        </>
      )}
    </details>
  )
}
