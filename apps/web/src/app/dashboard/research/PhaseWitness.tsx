import React, { useEffect, useState } from 'react'
import { Export, fmt, pct, save, Stat } from './common'
import { StudyTable } from './StudyViewport'
import type { Triage } from './phaseModel'
import {
  witnessStudy,
  witnessPacket,
  type WindowStudy,
} from './phaseWitness.mjs'

const fixed = (n: number) => n.toFixed(4)
const span = ([lo, hi]: [number, number]) => fixed(lo) + ' to ' + fixed(hi)
const scheme = (s: number) =>
  s ? 'Exponential · ' + s + ' meV/atom' : 'Equal weights'

export function PhaseWitness({
  data,
  credit,
}: {
  data: Triage
  credit: string
}) {
  const [series, update] = useState<WindowStudy[]>([])
  const [error, fail] = useState(false)
  const [windowSize, choose] = useState(25)
  const [scale, weigh] = useState(10)
  useEffect(() => {
    const controller = new AbortController()
    const { signal } = controller
    update([])
    fail(false)
    witnessStudy(data, signal).then(
      (rows) => {
        if (!signal.aborted) update(rows)
      },
      () => {
        if (!signal.aborted) fail(true)
      },
    )
    return () => controller.abort()
  }, [data])
  if (error)
    return (
      <p role="alert">
        The archived study could not be verified. Reload the phase study.
      </p>
    )
  const cell = series.find((r) => r.window === windowSize)
  if (!cell)
    return (
      <p role="status">Checking predictions and resampling element sets…</p>
    )
  const mix = cell.mixtures.find((m) => m.scale === scale)!
  function download() {
    const packet = witnessPacket(data, credit, series, windowSize, scale)
    save(
      'SPECTRA-phase-witness.json',
      JSON.stringify(packet, null, 2),
      'application/json',
    )
  }
  return (
    <>
      <div className="sp-heading">
        <div>
          <h2>Window transfer</h2>
          <p>
            How well does the 50 meV/atom model predict a conflict at a smaller
            energy difference?
          </p>
        </div>
        <Export label="Export window study" action={download} />
      </div>
      <section className="sp-panel">
        <h3>Hold the test set fixed</h3>
        <p>
          Keep all {fmt(cell.n)} compositions from the near-direct test set and
          their original scores. Count a conflict if the nearest failure falls
          inside the selected window. A composition with no nearby alternative
          counts as having no conflict.
        </p>
        <div className="sp-fields">
          <label>
            Transfer window
            <select
              value={windowSize}
              onChange={(e) => choose(+e.target.value)}
            >
              {series.map((r) => (
                <option key={r.window} value={r.window}>
                  {r.window} meV/atom
                </option>
              ))}
            </select>
          </label>
        </div>
        <div className="sp-stats" aria-live="polite">
          <Stat
            label="Observed conflicts"
            value={pct(cell.conflicts / cell.n)}
            detail={fmt(cell.conflicts) + ' of ' + fmt(cell.n)}
          />
          <Stat
            label="Mean frozen prediction"
            value={pct(cell.model.mean)}
            detail="Trained at 50 meV/atom"
          />
          <Stat
            label="Brier gain"
            value={fixed(cell.gain)}
            detail={'95% interval ' + span(cell.interval)}
          />
        </div>
        <p>
          Positive gain favors the model over space-group frequency. At{' '}
          {windowSize} meV/atom,{' '}
          {cell.interval[0] > 0
            ? 'the interval favors the model.'
            : cell.interval[1] < 0
              ? 'the interval favors space-group frequency.'
              : 'the interval includes zero.'}
        </p>
        <StudyTable name="Frozen model comparison">
          <table>
            <thead>
              <tr>
                <th>Predictor</th>
                <th>Mean</th>
                <th>Brier</th>
                <th>Log loss</th>
              </tr>
            </thead>
            <tbody>
              {(['model', 'spaceGroup', 'constant'] as const).map((key, i) => (
                <tr key={key}>
                  <td>
                    {['Anchor model', 'Space group', 'Training prevalence'][i]}
                  </td>
                  <td>{pct(cell[key].mean)}</td>
                  <td>{fixed(cell[key].brier)}</td>
                  <td>{fixed(cell[key].logLoss)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </StudyTable>
        <h3>Compare windows</h3>
        <StudyTable name="Transfer by energy window">
          <table>
            <thead>
              <tr>
                <th>meV/atom</th>
                <th>Conflicts</th>
                <th>Gain</th>
                <th>95% interval</th>
              </tr>
            </thead>
            <tbody>
              {series.map((r) => (
                <tr key={r.window}>
                  <td>
                    {r.window === windowSize ? (
                      <strong>{r.window} · selected</strong>
                    ) : (
                      r.window
                    )}
                  </td>
                  <td>{fmt(r.conflicts)}</td>
                  <td>{fixed(r.gain)}</td>
                  <td>{span(r.interval)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </StudyTable>
        <p className="sp-note">
          Each interval uses 2,000 paired draws from {fmt(cell.systems)}{' '}
          held-out element sets. These windows share compositions. The intervals
          describe sampling variation with the fitted model fixed.
        </p>
      </section>
      <section className="sp-panel">
        <h3>What if an alternative is required?</h3>
        <p>
          At {windowSize} meV/atom, {fmt(cell.confirmed)} compositions have a
          confirmed alternative. For {fmt(cell.uncertain)}, an earlier passing
          calculation could be missing from the saved evidence. The remaining{' '}
          {fmt(cell.n - cell.confirmed - cell.uncertain)} have no alternative
          inside.
        </p>
        <p>
          Across all possible choices of the uncertain members, the gain ranges
          from {span(cell.bounds)}. These bounds describe missing membership
          only. They do not include sampling uncertainty.
        </p>
      </section>
      <section className="sp-panel">
        <h3>Competing calculations</h3>
        <p>
          Compare the {fmt(cell.pairCount)} compositions with exactly two
          calculations at 50 meV/atom. At {windowSize} meV/atom,{' '}
          {fmt(cell.pairInside)} still have both calculations and{' '}
          {fmt(cell.pairConflicts)} have a failure.
        </p>
        <div className="sp-fields">
          <label>
            Mixture weighting
            <select value={scale} onChange={(e) => weigh(+e.target.value)}>
              {cell.mixtures.map((m) => (
                <option key={m.scale} value={m.scale}>
                  {scheme(m.scale)}
                </option>
              ))}
            </select>
          </label>
        </div>
        <div className="sp-stats" aria-live="polite">
          <Stat
            label="Mean weight on failures"
            value={pct(mix.mean)}
            detail={
              '95% interval ' +
              pct(mix.interval[0]) +
              ' to ' +
              pct(mix.interval[1])
            }
          />
          <Stat
            label="Equal weights"
            value={pct(cell.mixtures[0].mean)}
            detail={fmt(cell.pairSystems) + ' element sets'}
          />
        </div>
        <p>
          {scale
            ? 'The alternative receives exp(−ΔE/' +
              scale +
              ') times the anchor weight, with ΔE in meV/atom.'
            : 'Each calculation inside the window receives equal weight.'}{' '}
          Normalize within each composition and average across all pairs. An
          excluded alternative receives zero weight. These weights test
          assumptions about archived calculations and cannot predict physical
          phase fractions.
        </p>
        <p className="sp-note">{credit}</p>
      </section>
    </>
  )
}
