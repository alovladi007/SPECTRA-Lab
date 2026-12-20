import { StudyTable } from './StudyViewport'
import React, { useMemo, useState } from 'react'
import {
  dailyReview,
  methods,
  type Method,
  type Stability,
  type Study,
} from './dailyReview'
import { Export, Range, Reference, Stat, save, pct } from './common'

export function DailyInspection({
  data,
  stability,
  model,
  change,
  budget,
  allocate,
  period,
  setPeriod,
}: {
  data: Study
  stability: Stability
  model: Method
  change: (m: Method) => void
  budget: number
  allocate: (n: number) => void
  period: number
  setPeriod: (i: number) => void
}) {
  const [date, choose] = useState(''),
    [view, filter] = useState('all'),
    [threshold, setThreshold] = useState(80)
  const reports = useMemo(
    () => stability.methods.map((k) => dailyReview(data, stability, k, budget)),
    [data, stability, budget],
  )
  const policy = reports.find((r) => r.method === model)!
  const days = policy.days.filter((d) => d.window === period)
  const current = days.find((d) => d.date === date) ?? days[0]
  const { reference } = policy
  const rows = current.rows.filter(
    (r) =>
      view === 'all' ||
      (view === 'inspect' && r.inspect) ||
      (view === 'missed' && !r.inspect && r.failed) ||
      (view === 'fragile' && r.inspect && 100 * r.frequency < threshold),
  )
  const retained = policy.days
    .flatMap((d) => d.rows)
    .filter((r) => r.inspect && 100 * r.frequency >= threshold).length
  const { windows, hit_range, ...methodology } = stability
  function download() {
    save(
      'SPECTRA-daily-inspection.json',
      JSON.stringify(
        {
          citation:
            'McCann & Johnston (2008), UCI SECOM, CC BY 4.0. Derived rankings. doi:10.24432/C54305',
          policy:
            'Daily rank, descending original score then ascending source ID. Floor cumulative capacity within each forward window. Review cutoff describes stability only.',
          referenceMethod:
            'Uniform without replacement within each date. Distribution index is the number of captured failures.',
          refits:
            'Fraction selected in whole-training-day bootstrap refits at the same daily budget. This is not a probability of failure.',
          methodology: {
            ...methodology,
            windowDays: windows.map((w) => w.length),
            quantileLevels: [0.025, 0.5, 0.975],
            quantileMethod: 'lower',
            budgets: hit_range[0].length,
          },
          threshold,
          retained,
          selectedDate: current.date,
          trainThrough: data.folds.map((f) => f.train_end),
          comparisons: reports.map(
            ({
              method,
              found,
              falseAlarms,
              meanRefitHits,
              refitQuantiles,
              expectedOverlap,
            }) => ({
              method,
              found,
              falseAlarms,
              meanRefitHits,
              refitQuantiles,
              expectedOverlap,
            }),
          ),
          ...policy,
        },
        null,
        2,
      ),
      'application/json',
    )
  }
  return (
    <>
      <div className="sp-layout">
        <section className="sp-panel">
          <div className="sp-heading">
            <h3>Refit stability across dates</h3>
            <Export label="Export refit stability" action={download} />
          </div>
          <div className="sp-stats">
            <Stat
              label="Failures found"
              value={policy.found + ' / ' + policy.failures}
              detail={
                policy.reviews + ' reviews over ' + policy.days.length + ' days'
              }
            />
            <Stat
              label="Random review"
              value={reference.expected.toFixed(1)}
              detail={
                'Central 95% range · ' +
                reference.low +
                '–' +
                reference.high +
                ' found'
              }
            />
            <Stat
              label="Repeat selection"
              value={
                policy.expectedOverlap === null
                  ? '—'
                  : pct(policy.expectedOverlap, 1)
              }
              detail={
                'Mean overlap in ' + stability.draws + ' refits per window'
              }
            />
          </div>
          <h3>Compare ranking methods</h3>
          <StudyTable name="Inspection methods">
            <table>
              <thead>
                <tr>
                  <th>Method</th>
                  <th>Found</th>
                  <th>False alarms</th>
                  <th>Refit mean</th>
                  <th>Refit 95% range</th>
                  <th>Repeat selection</th>
                </tr>
              </thead>
              <tbody>
                {reports.map((r) => (
                  <tr key={r.method} data-on={r.method === model}>
                    <td>
                      <button
                        className="sp-link"
                        onClick={() => change(r.method)}
                      >
                        {methods[r.method]}
                      </button>
                    </td>
                    <td>{r.found}</td>
                    <td>{r.falseAlarms}</td>
                    <td>{r.meanRefitHits.toFixed(1)}</td>
                    <td>
                      {r.refitQuantiles[0]}–{r.refitQuantiles[2]}
                    </td>
                    <td>
                      {r.expectedOverlap === null
                        ? '—'
                        : pct(r.expectedOverlap, 1)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </StudyTable>
          <p>
            Rank within each date after its tests are available. Carry
            fractional inspection slots to the next day in the same window. The
            random comparison draws the same number of tests per day without
            replacement.
          </p>
          <details>
            <summary>How stable are the choices?</summary>
            <p>
              Each refit resamples complete training days with replacement. It
              fits the preprocessing and model again, keeping the future tests
              fixed. The refit range gives the 2.5th and 97.5th percentiles of
              failures found over all four windows, combining independently
              resampled histories. Repeat selection measures the mean share of
              the original inspection list selected again. It can be high for a
              model that misses many failures.
            </p>
            <p>
              The central 95% range describes random daily selection,
              conditional on observed failures. Exploring multiple budgets can
              favor chance findings. Sensor availability and reporting delays
              are unknown. This retrospective exercise cannot validate a
              production alarm.
            </p>
          </details>
        </section>
        <aside className="sp-panel sp-tools">
          <h3>Inspection settings</h3>
          <label>
            Rank by
            <select
              value={model}
              onChange={(e) => change(e.target.value as Method)}
            >
              {stability.methods.map((k) => (
                <option key={k} value={k}>
                  {methods[k]}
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
          <Range
            label="Repeat selection cutoff"
            min={0}
            max={100}
            step={5}
            value={threshold}
            change={setThreshold}
            unit="%"
          />
          <Stat
            label="Reviews below cutoff"
            value={policy.reviews - retained + ' / ' + policy.reviews}
            detail="Flags choices for discussion without changing the queue."
          />
        </aside>
      </div>
      <section className="sp-panel">
        <div className="sp-heading">
          <h3>Daily failure capture</h3>
          <label>
            Forward window
            <select
              value={period}
              onChange={(e) => {
                setPeriod(+e.target.value)
                choose('')
              }}
            >
              {data.folds.map((f, i) => (
                <option key={i} value={i}>
                  {f.start} – {f.end}
                </option>
              ))}
            </select>
          </label>
        </div>
        <p>
          Training ends {data.folds[period].train_end}. Choose a day to inspect
          its rankings. Each column shows failures found out of all failures
          that day.
        </p>
        <div className="sp-days">
          {days.map((day) => (
            <button
              key={day.date}
              aria-pressed={current.date === day.date}
              onClick={() => choose(day.date)}
              aria-label={
                day.date +
                ', ' +
                day.found +
                ' of ' +
                day.failures +
                ' failures found in ' +
                day.capacity +
                ' reviews'
              }
            >
              <small>{day.date.slice(5)}</small>
              <span className="sp-day-bars">
                <span
                  style={{
                    height: pct(
                      day.failures /
                        Math.max(1, ...days.map((d) => d.failures)),
                    ),
                  }}
                >
                  <span
                    style={{
                      height: pct(day.found / Math.max(day.failures, 1)),
                    }}
                  />
                </span>
              </span>
              <b>
                {day.found}/{day.failures}
              </b>
            </button>
          ))}
        </div>
        <div className="sp-heading">
          <div>
            <h3>Queue for {current.date}</h3>
            <p>
              {current.capacity} of {current.rows.length} tests selected ·{' '}
              {current.failures - current.found} failures missed
            </p>
          </div>
          <label>
            Show rows
            <select value={view} onChange={(e) => filter(e.target.value)}>
              <option value="all">All tests</option>
              <option value="inspect">Selected</option>
              <option value="missed">Missed failures</option>
              <option value="fragile">Selected below cutoff</option>
            </select>
          </label>
        </div>
        <p>
          Repeat selection is the fraction of refits that selected the test at
          this capacity. The original model score is uncalibrated. Neither
          column measures failure probability.
        </p>
        <StudyTable name="Daily inspection queue">
          <table>
            <thead>
              <tr>
                <th>Rank</th>
                <th>Source row</th>
                <th>Score</th>
                <th>Queue</th>
                <th>Observed</th>
                <th>Repeat selection</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.id} data-on={r.inspect}>
                  <td>{r.rank}</td>
                  <td>{r.id}</td>
                  <td>{r.score.toFixed(4)}</td>
                  <td>{r.inspect ? 'Review' : 'Skip'}</td>
                  <td>{r.failed ? 'Failed' : 'Passed'}</td>
                  <td>
                    {pct(r.frequency, 1)}
                    {r.inspect && 100 * r.frequency < threshold
                      ? ' · below cutoff'
                      : ''}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </StudyTable>
        {!rows.length && <p>No tests match this filter on the selected day.</p>}
        <p className="sp-note">
          Derived from McCann and Johnston,{' '}
          <Reference href="https://doi.org/10.24432/C54305">
            UCI SECOM (2008)
          </Reference>{' '}
          ·{' '}
          <Reference href="https://creativecommons.org/licenses/by/4.0/">
            CC BY 4.0
          </Reference>
          . Equal scores use ascending source row.
        </p>
      </section>
    </>
  )
}
