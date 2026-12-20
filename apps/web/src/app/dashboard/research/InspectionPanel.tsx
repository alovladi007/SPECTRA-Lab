import React, { useMemo, useState } from 'react'
import {
  buildCalendar,
  replay,
  randomReview,
  pairedWindows,
  capacitySteps,
} from './inspection'
import { StudyTable } from './StudyViewport'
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
  setCapacity,
}: {
  study: Study
  feedback: Feedback
  method: Method
  capacity: number
  setCapacity: (value: number) => void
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
  const steps = useMemo(() => {
    const policy = feedback.profiles.find(
      (p) => p.span === span && p.delay === delay && p.cadence === cadence,
    )!
    return capacitySteps(replay(calendar, feedback, policy, method, 100))
  }, [calendar, feedback, span, delay, cadence, method])
  const step = steps[capacity - 1]
  const dips = steps.filter((s) => s.delta < 0)
  const windows = pairedWindows(current, reference)
  const gained = windows.flatMap((w) => w.gained)
  const lost = windows.flatMap((w) => w.lost)
  const overlap = windows.reduce((sum, w) => sum + w.shared, 0)
  const signed = (x: number) => (x > 0 ? '+' + x : String(x))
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
                  selectedDate: day.date,
                  windows,
                  comparison:
                    'Delta is delayed minus zero-delay failures found. deltaWithoutWindow omits that window from both tallies without retraining.',
                  overlap,
                  gained,
                  lost,
                  random,
                  breakdown,
                  capacitySweep: {
                    comparison:
                      'One percentage point above the preceding budget, from zero. Added and removed count all movements. Gained and lost list failed source rows only. Expected is random review under the same daily limits.',
                    bounds:
                      'Hindsight counts only. Sum the minimum and maximum possible hits for each fixed daily queue size. windowMaximum permits moving reviews within each window. Misses partition into window capacity, daily allocation and the remaining difference from perfect daily rankings.',
                    steps,
                  },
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
          <h4>How many failures could these slots cover?</h4>
          <p>
            With the same daily slot counts, any ranking would find between{' '}
            {step.minimumHits} and {step.maximumHits} of {current.failures}{' '}
            failures. Moving slots freely within each window gives an upper
            limit of {step.windowMaximum}.
          </p>
          <p>
            Of {current.failures - current.hits} missed failures,{' '}
            {step.missedAtWindowLimit} exceed whole-window capacity,{' '}
            {step.missedFromDailyLimits} more exceed daily limits and{' '}
            {step.missedWithinDailyQueues} remain below the best possible daily
            ranking.
          </p>
          <p className="sp-note">
            These bounds use the observed labels after testing. They describe
            counts only. They cannot identify which specific failures a new
            model would find.
          </p>
          <h4>Failures found at equal capacity</h4>
          <StudyTable name="Reporting lag by refit frequency">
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
          </StudyTable>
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
          <p>
            On this date, {day.caught.length} of {day.failed.length} failures
            were found. With {day.slots} slots the possible range is{' '}
            {day.minimumHits}–{day.maximumHits}.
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
        <h4>What changes with one more percentage point?</h4>
        <p>
          Moving from {capacity - 1}% to {capacity}% adds {step.added} reviews
          and drops {step.removed} from the earlier queues. The change in
          failures found is {signed(step.delta)}.
        </p>
        <p className="sp-note">
          Daily slots come from differences between rounded cumulative
          allowances. A larger budget can shift a slot to an earlier day even
          when all rankings stay fixed. In this replay, {dips.length} of 100
          steps reduce the number of failures found.
        </p>
        {dips.length > 0 && (
          <label>
            Explore a decline
            <select
              value={step.delta < 0 ? capacity : ''}
              onChange={(e) => setCapacity(+e.target.value)}
            >
              <option disabled value="">
                Select a capacity step
              </option>
              {dips.map((v) => (
                <option key={v.capacity} value={v.capacity}>
                  {v.capacity - 1}% → {v.capacity}% · {signed(v.delta)} found
                </option>
              ))}
            </select>
          </label>
        )}
        <StudyTable name="Inspection capacity sensitivity">
          <table>
            <thead>
              <tr>
                <th>Capacity</th>
                <th>Reviews</th>
                <th>Added</th>
                <th>Dropped</th>
                <th>Failures found</th>
                <th>Change</th>
                <th>Possible with daily slots</th>
                <th>Random mean</th>
              </tr>
            </thead>
            <tbody>
              {steps.slice(Math.max(0, capacity - 4), capacity + 3).map((s) => (
                <tr key={s.capacity} data-on={capacity === s.capacity}>
                  <td>
                    <button
                      className="sp-link"
                      aria-pressed={s.capacity === capacity}
                      onClick={() => setCapacity(s.capacity)}
                    >
                      {s.capacity}%
                    </button>
                  </td>
                  <td>{s.reviewed}</td>
                  <td>{s.added}</td>
                  <td>{s.removed}</td>
                  <td>{s.hits}</td>
                  <td>{signed(s.delta)}</td>
                  <td>
                    {s.minimumHits}–{s.maximumHits}
                  </td>
                  <td>{s.expected.toFixed(2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </StudyTable>
        {(['gained', 'lost'] as const).map((key) => (
          <p key={key}>
            Failed rows {key} at {capacity}%{' '}
            {step[key].length
              ? step[key].map(({ id, date: when }) => (
                  <button
                    key={id}
                    className="sp-link"
                    onClick={() =>
                      choose(current.days.findIndex((d) => d.date === when))
                    }
                  >
                    {id} · {when}
                  </button>
                ))
              : '— none'}
          </p>
        ))}
        <p className="sp-note">
          Select a failed row to inspect its date above. The export includes
          every capacity from 1% through 100%. These comparisons reuse the same
          test dates.
        </p>
        <h4>Does one window drive the difference?</h4>
        <p>
          At {delay} days of lag, the change in failures found across all
          windows is {signed(current.hits - reference.hits)} versus zero delay.
          Select a window to inspect its first test date.
        </p>
        <StudyTable name="Reporting lag by test window">
          <table>
            <thead>
              <tr>
                <th>Test window</th>
                <th>Reviews</th>
                <th>Failures</th>
                <th>At {delay} days</th>
                <th>Zero delay</th>
                <th>Change</th>
                <th>Change without window</th>
              </tr>
            </thead>
            <tbody>
              {windows.map((w) => (
                <tr key={w.window} data-on={day.window === w.window}>
                  <td>
                    <button
                      className="sp-link"
                      aria-pressed={day.window === w.window}
                      onClick={() =>
                        choose(
                          current.days.findIndex((d) => d.date === w.start),
                        )
                      }
                    >
                      {w.start} – {w.end}
                    </button>
                  </td>
                  <td>{w.reviews}</td>
                  <td>{w.failures}</td>
                  <td>{w.hits}</td>
                  <td>{w.zeroDelayHits}</td>
                  <td>{signed(w.delta)}</td>
                  <td>{signed(w.deltaWithoutWindow)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </StudyTable>
        <p className="sp-note">
          The last column removes each window from both totals. Training
          histories and review slots stay fixed. The remaining windows can share
          training data, so these differences are descriptive.
        </p>
        <h4>Daily review history</h4>
        <StudyTable name="Daily reporting history">
          <table>
            <thead>
              <tr>
                <th>Test date</th>
                <th>Last training date</th>
                <th>Reviews</th>
                <th>Found</th>
                <th>Missed</th>
                <th>Daily maximum</th>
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
                  <td>{r.maximumHits}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </StudyTable>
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
