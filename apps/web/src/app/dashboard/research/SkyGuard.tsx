import React, { useState } from 'react'
import { Export, Range, Stat, fmt, pct, save } from './common'
import { replayGuard, type Guard } from './skySensitivity'
import type { LayoutTest } from './skyModel'

export function SkyGuard({
  study,
  guard,
  choices,
  select,
}: {
  study: LayoutTest
  guard: Guard
  choices: number[]
  select: (id: number) => void
}) {
  const [consensus, change] = useState(100),
    [limit, cap] = useState(1),
    [status, filter] = useState('missed'),
    [count, more] = useState(8)
  const baseline = replayGuard(study, guard, 0, null),
    votes = replayGuard(study, guard, consensus, null),
    adjusted = replayGuard(study, guard, consensus, limit || null)
  const matched = adjusted.records
    .filter(
      (row) =>
        status === 'all' ||
        (status === 'missed' && row.passes && row.original <= -1) ||
        (status === 'severe' && row.accept && row.gain <= -1) ||
        (status === 'skipped' && !row.accept && row.original > 0) ||
        (status === 'scaled' && row.accept && row.scale < 1),
    )
    .sort((a, b) => a.original - b.original)
  const download = () =>
    save(
      'SPECTRA-transfer-sensitivity.json',
      JSON.stringify(
        {
          studySha256: guard.base,
          analysisSha256: guard.script,
          seed: guard.seed,
          draws: guard.draws,
          notes:
            'Archive replay. Acceptance uses only the earlier sweep. The cap uses simultaneous gate and body readings. All outcomes including rejected counterfactuals use the second drain trace. Not a production correction.',
          filter: status,
          visibleMatches: matched.map((r) => r.specimen),
          ...adjusted,
        },
        null,
        2,
      ),
      'application/json',
    )
  return (
    <section className="sp-panel">
      <div className="sp-heading">
        <div>
          <h3>Transfer failure review</h3>
          <p>
            Replay all {study.records.length} eligible file pairs. No
            measurement is overwritten.
          </p>
        </div>
        <Export label="Export transfer sensitivity" action={download} />
      </div>
      <div className="sp-stats">
        <Stat
          label="Kept for comparison"
          value={adjusted.kept + ' / ' + study.records.length}
          detail={adjusted.scaled + ' predictions rescaled'}
        />
        <Stat
          label="Severe after adjustment"
          value={fmt(adjusted.severe)}
          detail="At least twice the residual energy"
        />
        <Stat
          label="Helpful files skipped"
          value={fmt(adjusted.skippedHelpful)}
          detail="Before rescaling"
        />
      </div>
      <div className="sp-fields">
        <Range
          label="Minimum agreement"
          min={0}
          max={100}
          change={change}
          value={consensus}
          unit="%"
        />
        <label>
          Predicted amplitude cap
          <select value={limit} onChange={(e) => cap(+e.target.value)}>
            <option value="0">No cap</option>
            {[0.25, 0.5, 1, 2].map((v) => (
              <option key={v} value={v}>
                {v} × prior drain norm
              </option>
            ))}
          </select>
        </label>
      </div>
      <p>
        Start with files that passed the earlier zero-body check. Require a
        share of {fmt(guard.draws)} resampled sets of other layouts to agree.
        Then limit the reconstruction amplitude using the earlier drain norm and
        the new gate and body readings.
      </p>
      <div className="sp-scroll">
        <table>
          <thead>
            <tr>
              <th>Screen</th>
              <th>Kept</th>
              <th>Improved</th>
              <th>Severe</th>
              <th>Median reduction</th>
              <th>Worst ratio</th>
            </tr>
          </thead>
          <tbody>
            {[baseline, votes, adjusted].map((v, i) => (
              <tr key={i} data-on={i === 2}>
                <td>
                  {
                    ['Earlier sweep', 'With agreement', 'With amplitude rule'][
                      i
                    ]
                  }
                </td>
                <td>{v.kept}</td>
                <td>{v.improved}</td>
                <td>{v.severe}</td>
                <td>{v.median === null ? '—' : pct(v.median, 1)}</td>
                <td>{v.worst === null ? '—' : v.worst.toFixed(2) + '×'}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="sp-note">
        All four severe misses passed even at unanimous agreement. A cap can
        still fail if the new drain signal shrinks or reverses alignment. These
        rules were explored after observing this archive. Independent
        measurements are needed.
      </p>
      <div className="sp-heading">
        <h3>{matched.length} matching files</h3>
        <label>
          Failure review filter
          <select
            value={status}
            onChange={(e) => {
              filter(e.target.value)
              more(8)
            }}
          >
            <option value="missed">Severe after earlier check</option>
            <option value="severe">Still severe</option>
            <option value="skipped">Helpful but skipped</option>
            <option value="scaled">Rescaled</option>
            <option value="all">All eligible files</option>
          </select>
        </label>
      </div>
      <div className="sp-scroll">
        <table>
          <thead>
            <tr>
              <th>Pair</th>
              <th>Family</th>
              <th>Layout</th>
              <th>Agreement</th>
              <th>Drain norm change</th>
              <th>Original ratio</th>
              <th>Adjusted ratio</th>
            </tr>
          </thead>
          <tbody>
            {matched.slice(0, count).map((r) => (
              <tr key={r.specimen}>
                <td>
                  {choices.includes(+r.specimen) ? (
                    <button
                      className="sp-link"
                      onClick={() => select(+r.specimen)}
                    >
                      Open {r.specimen}
                    </button>
                  ) : (
                    r.specimen
                  )}
                </td>
                <td>{r.family}</td>
                <td>{r.layout}</td>
                <td>
                  {r.votes} / {guard.draws}
                </td>
                <td>
                  {r.drainChange === null
                    ? '—'
                    : r.drainChange.toFixed(3) + '×'}
                </td>
                <td>{(1 - r.original).toFixed(2)}×</td>
                <td>{r.accept ? (1 - r.gain).toFixed(2) + '×' : 'Skipped'}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {count < matched.length && (
        <button className="sp-link" onClick={() => more(count + 20)}>
          Show more files
        </button>
      )}
      <details>
        <summary>What was withheld?</summary>
        <p>
          All devices sharing the target layout are excluded from coefficient
          fitting. Sample the remaining layout medians with replacement and
          check each resulting fit against the target device’s earlier sweep.
          The second drain reading is withheld until scoring. The archive’s
          original exclusion of flat test traces still applies.
        </p>
        <p>
          Ratios divide the residual squared error by the energy of the observed
          drain fluctuation. Values below one indicate improvement. Drain norm
          change compares the observed second sweep with the earlier one. Only
          the online archive contains every source pair. Local imports are
          outside this study.
        </p>
      </details>
    </section>
  )
}
