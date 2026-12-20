import React, { useMemo, useState } from 'react'
import { buildCalendar, replay, randomReview } from './inspection'
import type { Feedback, Method, Cadence } from './inspection'
import type { Study } from './Yield'
import { Export, save, Stat, fmt, pct } from './common'

const timing = { window: 'Window start', week: 'Weekly', day: 'Daily' }
const methods = {
  linear: 'Logistic regression',
  trees: 'Extra trees',
  missing: 'Missing values alone',
}
export function Inspection({
  study,
  feedback,
  method,
  capacity,
}: {
  study: Study
  feedback: Feedback
  method: Method
  capacity: number
}) {
  const [cadence, setCadence] = useState<Cadence>('window')
  const [span, setSpan] = useState(0)
  const [delay, setDelay] = useState(7)
  const [date, choose] = useState(0)
  const calendar = useMemo(() => buildCalendar(study), [study])
  const results = useMemo(
    () =>
      feedback.profiles
        .filter((p) => p.span === span)
        .map((p) => replay(calendar, feedback, p, method, capacity)),
    [calendar, feedback, span, method, capacity],
  )
  const current = results.find(
    (r) => r.delay === delay && r.cadence === cadence,
  )!
  const reference = results.find((r) => r.cadence === cadence && r.delay === 0)!
  const baseline = new Set(reference.days.flatMap((d) => d.queue))
  const reviewed = new Set(current.days.flatMap((d) => d.queue))
  const gained = current.days
    .flatMap((d) => d.caught)
    .filter((id) => !baseline.has(id))
  const lost = reference.days
    .flatMap((d) => d.caught)
    .filter((id) => !reviewed.has(id))
  const overlap = [...reviewed].filter((id) => baseline.has(id)).length
  const random = useMemo(() => randomReview(current.days), [current])
  const day = current.days[date]
  const delays = results
    .filter((r) => r.cadence === 'window')
    .map((r) => r.delay)
  const { source, code, model_code, sklearn, numpy, fits } = feedback
  const identity = { source, code, model_code, sklearn, numpy, fits }
  const breakdown = results.map(({ cadence, span, delay, hits }) => ({
    cadence,
    span,
    delay,
    hits,
  }))
  return (
    <>
      <div className="sp-heading">
        <div>
          <h3>Daily inspection</h3>
          <p>
            {methods[method]} · {capacity}% capacity · {current.days.length}{' '}
            test dates · UCI SECOM
          </p>
        </div>
        <Export
          label="Export daily inspection"
          action={() =>
            save(
              'SPECTRA-daily-inspection.json',
              JSON.stringify(
                {
                  citation:
                    'McCann & Johnston, UCI SECOM (2008), doi:10.24432/C54305, CC BY 4.0. Derived daily rankings.',
                  identity,
                  sourceRows:
                    'One-based UCI line numbers. Window index starts at zero.',
                  allocation:
                    'Floor of cumulative capacity within each window, less prior slots.',
                  current,
                  zeroDelay: reference,
                  overlap,
                  gained,
                  lost,
                  random,
                  breakdown,
                },
                null,
                2,
              ),
            )
          }
        />
      </div>
      <div className="sp-layout">
        <section className="sp-panel">
          <div className="sp-stats">
            <Stat
              label="Failures found"
              value={current.hits + ' / ' + current.failures}
              detail={pct(current.hits / current.failures, 1) + ' recall'}
            />
            <Stat
              label="Reviews"
              value={fmt(current.reviewed)}
              detail={current.reviewed - current.hits + ' false alarms'}
            />
            <Stat
              label="Random review"
              value={random.expected.toFixed(1)}
              detail={
                '95% range ' + random.low + '–' + random.high + ' failures'
              }
            />
          </div>
          <h4>Failures found at equal capacity</h4>
          <div className="sp-scroll">
            <table>
              <thead>
                <tr>
                  <th>Lag in days</th>
                  {Object.values(timing).map((v) => (
                    <th key={v}>{v}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {delays.map((d) => (
                  <tr key={d} data-on={d === delay}>
                    <td>{d}</td>
                    {results
                      .filter((r) => r.delay === d)
                      .map((r) => (
                        <td key={r.cadence}>
                          <button
                            className="sp-link"
                            aria-pressed={r === current}
                            aria-label={
                              timing[r.cadence] +
                              ', ' +
                              d +
                              ' days, ' +
                              r.hits +
                              ' found'
                            }
                            onClick={() => {
                              setCadence(r.cadence)
                              setDelay(d)
                            }}
                          >
                            {r === current ? (
                              <strong>✓ {r.hits}</strong>
                            ) : (
                              r.hits
                            )}
                          </button>
                        </td>
                      ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p>
            With a {delay}-day lag, {timing[cadence].toLowerCase()} refits found{' '}
            {current.hits} failures. With immediately available prior days, they
            found {reference.hits}.
          </p>
          <details>
            <summary>
              {overlap} shared inspections · {gained.length} failures gained ·{' '}
              {lost.length} lost
            </summary>
            <p>
              Relative to zero delay at the same refit frequency and history,{' '}
              {current.reviewed - overlap} review slots changed. UCI source rows
              below start at 1.
            </p>
            <p>
              Failures found only with this delay —{' '}
              {gained.join(', ') || 'none'}
            </p>
            <p>
              Failures found only with zero delay — {lost.join(', ') || 'none'}
            </p>
          </details>
          <p className="sp-note">
            Every column ranks the same {fmt(current.total)} tests one day at a
            time. Unused fractions carry to the next day within each window. The
            reference draws the same number of tests uniformly without
            replacement each day. Its range describes random selection only.
          </p>
        </section>
        <section className="sp-panel sp-tools">
          <h4>Training schedule</h4>
          <label>
            History before cutoff
            <select value={span} onChange={(e) => setSpan(+e.target.value)}>
              <option value={0}>All earlier labels</option>
              <option value={28}>28 calendar days</option>
              <option value={14}>14 calendar days</option>
            </select>
          </label>
          <label>
            Refit frequency
            <select
              value={cadence}
              onChange={(e) => setCadence(e.target.value as Cadence)}
            >
              {Object.entries(timing).map(([key, v]) => (
                <option key={key} value={key}>
                  {v}
                </option>
              ))}
            </select>
          </label>
          <label>
            Reporting lag
            <select value={delay} onChange={(e) => setDelay(+e.target.value)}>
              {delays.map((d) => (
                <option value={d} key={d}>
                  {d} days
                </option>
              ))}
            </select>
          </label>
          <label>
            Inspection date
            <select value={date} onChange={(e) => choose(+e.target.value)}>
              {current.days.map((r, i) => (
                <option key={r.date} value={i}>
                  {r.date} · {r.caught.length}/{r.failed.length} found
                </option>
              ))}
            </select>
          </label>
          <div className="sp-readout">
            <b>
              {day.slots} of {day.n} reviewed
            </b>
            <span>Refit {day.anchor}</span>
          </div>
          <p>
            Training used {day.training} tests from {day.first} through{' '}
            {day.last}, including {day.trainFails} failures. The fit excludes
            its own date and the preceding {delay} days.
          </p>
          <p>Review queue in rank order</p>
          <b>{day.queue.join(', ') || 'No slots on this date'}</b>
          <p>Missed failure rows</p>
          <b>
            {day.failed.filter((i) => !day.caught.includes(i)).join(', ') ||
              'None'}
          </b>
        </section>
      </div>
      <section className="sp-panel">
        <h4>Daily review history</h4>
        <div className="sp-scroll">
          <table>
            <thead>
              <tr>
                <th>Test date</th>
                <th>Last training date</th>
                <th>Reviews</th>
                <th>Found</th>
                <th>Missed</th>
              </tr>
            </thead>
            <tbody>
              {current.days.map((r, i) => (
                <tr data-on={date === i} key={r.date}>
                  <td>
                    <button className="sp-link" onClick={() => choose(i)}>
                      {r.date}
                    </button>
                  </td>
                  <td>{r.last}</td>
                  <td>
                    {r.slots} / {r.n}
                  </td>
                  <td>{r.caught.length}</td>
                  <td>{r.failed.length - r.caught.length}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="sp-note">
          The model and capacity controls above apply to both replays. Weekly
          refits use the first observed test date of each ISO week. These{' '}
          {feedback.profiles.length} schedules reuse the same dates. Validate
          any selected policy on later data. No review queue is sent to
          production.
        </p>
      </section>
    </>
  )
}
