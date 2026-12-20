import type { Feedback } from './inspection'
import { Inspection } from './InspectionPanel'
import React, { useState } from 'react'
import { Export, fmt, pct, Range, Reference, Stat, save } from './common'
import { DailyInspection } from './DailyInspection'
import {
  methods as label,
  type Study,
  type Stability,
  type Method as Key,
  type Fold,
} from './dailyReview'
export type { Study } from './dailyReview'
export function Yield({
  data,
  stability,
  feedback,
}: {
  data: Study
  stability: Stability
  feedback: Feedback
}) {
  const [daily, switchMode] = useState(false)
  const [model, change] = useState<Key>('linear'),
    [budget, allocate] = useState(10)
  const [period, setPeriod] = useState(0),
    fold = data.folds[period]
  const reviewed = (f: Fold) =>
    f.ranked[model].slice(0, Math.floor((f.n * budget) / 100))
  const caught = (f: Fold) => reviewed(f).reduce((s, r) => s + r[1], 0)
  const n = data.folds.reduce((s, f) => s + reviewed(f).length, 0)
  const hit = data.folds.reduce((s, f) => s + caught(f), 0),
    fail = data.folds.reduce((s, f) => s + f.fail, 0)
  return (
    <>
      <div className="sp-heading">
        <div>
          <h2>Yield review simulator</h2>
          <p>
            Replay {fmt(data.rows)} real production tests and{' '}
            {fmt(data.observed)} observed sensor values.
          </p>
        </div>
        {!daily && (
          <Export
            label="Export replay"
            action={() =>
              save(
                'SPECTRA-SECOM.json',
                JSON.stringify(
                  {
                    citation:
                      'McCann & Johnston (2008), UCI SECOM, CC BY 4.0. Derived scores. doi:10.24432/C54305',
                    model,
                    budget,
                    data,
                  },
                  null,
                  2,
                ),
              )
            }
          />
        )}
      </div>
      <div className="sp-segment" role="group" aria-label="Review timing">
        <button aria-pressed={!daily} onClick={() => switchMode(false)}>
          Window and daily replay
        </button>
        <button aria-pressed={daily} onClick={() => switchMode(true)}>
          Refit stability
        </button>
      </div>
      {daily ? (
        <DailyInspection
          {...{
            data,
            stability,
            model,
            change,
            budget,
            allocate,
            period,
            setPeriod,
          }}
        />
      ) : (
        <>
          <div className="sp-layout">
            <section className="sp-panel">
              <div className="sp-stats">
                <Stat
                  label="Failures found"
                  value={hit + ' / ' + fail}
                  detail="Four future windows"
                />
                <Stat
                  label="False alarms"
                  value={fmt(n - hit)}
                  detail={fmt(n) + ' reviews'}
                />
                <Stat
                  label="Recall"
                  value={pct(hit / fail, 1)}
                  detail="At selected capacity"
                />
              </div>
              <h3>Failure capture by window</h3>
              {data.folds.map((f, i) => (
                <button
                  key={f.start}
                  className="sp-budget"
                  onClick={() => setPeriod(i)}
                  aria-pressed={period === i}
                >
                  <span>
                    {f.start.slice(5)} – {f.end.slice(5)}
                  </span>
                  <span className="sp-meter">
                    <span style={{ width: pct(caught(f) / f.fail) }} />
                  </span>
                  <b>
                    {caught(f)} of {f.fail}
                  </b>
                </button>
              ))}
              <p className="sp-note">
                Training expands up to the day before each window, using only
                prior labels. A fixed share of each future batch is ranked for
                retrospective review. Sensor names and their availability before
                testing are unknown.
              </p>
            </section>
            <section className="sp-panel sp-tools">
              <h3>Review capacity</h3>
              <label>
                Rank by
                <select
                  value={model}
                  onChange={(e) => change(e.target.value as Key)}
                >
                  {Object.entries(label).map(([k, v]) => (
                    <option key={k} value={k}>
                      {v}
                    </option>
                  ))}
                </select>
              </label>
              <Range
                label="Share inspected"
                min={1}
                max={100}
                value={budget}
                change={allocate}
                unit="%"
              />
              <div className="sp-readout">
                <b>
                  {fold.start} to {fold.end}
                </b>
              </div>
              <p>
                Trained on {fold.train} rows through {fold.train_end}, including{' '}
                {fold.train_fail} failures. Reviewed {reviewed(fold).length} of{' '}
                {fold.n} tests.
              </p>
              <p>Failures caught by source row</p>
              <b>
                {reviewed(fold)
                  .filter((r) => r[1])
                  .map((r) => r[0])
                  .join(', ') || 'None'}
              </b>
            </section>
          </div>
          <section className="sp-panel">
            <h3>Forward validation · {label[model]}</h3>
            <div className="sp-scroll">
              <table>
                <thead>
                  <tr>
                    <th>Start</th>
                    <th>Failure rate</th>
                    <th>Average precision</th>
                    <th>AP minus rate, 95% interval</th>
                    <th>ROC AUC</th>
                  </tr>
                </thead>
                <tbody>
                  {data.folds.map((f, i) => (
                    <tr data-on={i === period} key={i}>
                      <td>
                        <button
                          className="sp-link"
                          onClick={() => setPeriod(i)}
                        >
                          {f.start}
                        </button>
                      </td>
                      <td>{pct(f.fail / f.n)}</td>
                      <td>{pct(f.metrics[model].ap)}</td>
                      <td>
                        {f.metrics[model].ap_minus_prevalence_ci
                          .map((q) => pct(q, 1))
                          .join(' to ')}
                      </td>
                      <td>{f.metrics[model].auc.toFixed(3)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="sp-note">
              Intervals resample whole calendar days 500 times with fixed
              predictions. Scores rank risk within a batch and are uncalibrated.
              This replay cannot establish a causal process change or a
              production alarm threshold. Adapted from McCann and Johnston,{' '}
              <Reference href="https://doi.org/10.24432/C54305">
                UCI SECOM (2008)
              </Reference>{' '}
              ·{' '}
              <Reference href="https://creativecommons.org/licenses/by/4.0/">
                CC BY 4.0
              </Reference>
              .
            </p>
          </section>
          <Inspection
            study={data}
            feedback={feedback}
            capacity={budget}
            setCapacity={allocate}
            method={model}
          />
        </>
      )}
    </>
  )
}
