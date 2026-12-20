import React, { useMemo, useState } from 'react'
import type { Triage } from './phaseModel'
import { Export, Stat, fmt, pct, save } from './common'
import { StudyTable, useStudyWidth } from './StudyViewport'
import {
  join,
  primary,
  windows,
  radii,
  scales,
  study,
  packet,
  contribution,
  type Alternatives,
  type Settings,
} from './phaseBoundModel'

const label = (s: number) =>
  s ? 'Exponential · ' + s + ' meV/atom' : 'Equal weights'
const threshold = (a: number[]) =>
  a[0] >= 0.25
    ? 'Always at least 25%'
    : a[2] < 0.25
      ? 'Always below 25%'
      : 'Can cross 25%'

export function PhaseBounds({
  data,
  archive,
  credit,
}: {
  data: Triage
  archive: Alternatives
  credit: string
}) {
  const groups = useMemo(() => {
    try {
      return join(data, archive)
    } catch {
      return null
    }
  }, [data, archive])
  const [settings, set] = useState<Settings>(primary)
  const [key, pick] = useState(''),
    [query, search] = useState('')
  const result = useMemo(
    () => (groups ? study(groups, settings) : null),
    [groups, settings],
  )
  const ranked = useMemo(
    () =>
      result
        ? [...result.rows].sort(
            (a, b) => b.shares[2] - b.shares[0] - (a.shares[2] - a.shares[0]),
          )
        : [],
    [result],
  )
  const { ref, width } = useStudyWidth(750)
  if (!result || !groups)
    return (
      <p role="alert">
        The alternative records did not match the test roster. Reload the study.
      </p>
    )
  const { means, atQuarter, conflicts, n } = result
  const choices = ranked.filter((r) =>
    r.key.toLowerCase().includes(query.trim().toLowerCase()),
  )
  const index = Math.max(
    0,
    choices.findIndex((r) => r.key === key),
  )
  const chosen = choices[index]
  const start = Math.floor(index / 50) * 50
  const page = choices.slice(start, start + 50)
  const evidence = chosen ? groups.get(chosen.key) : null
  const x = (p: number) => 20 + (width - 40) * p
  const eligible = radii.filter((b) => settings.window + b <= 50)
  const change = (s: Settings) => {
    set(s)
    pick('')
  }
  const download = () => {
    if (!chosen) return
    save(
      'SPECTRA-mixture-bounds.json',
      JSON.stringify(
        packet(data, credit, groups, settings, chosen.key),
        null,
        2,
      ),
      'application/json',
    )
  }
  return (
    <>
      <div className="sp-heading">
        <div>
          <h2>Mixture bounds</h2>
          <p>
            Could a change in the energy difference alter how much weight falls
            on failing calculations?
          </p>
        </div>
        {chosen && <Export label="Export mixture bounds" action={download} />}
      </div>
      <section className="sp-panel">
        <div className="sp-row">
          <h3>Stress test the energy window</h3>
          <button
            className="sp-action"
            onClick={() => {
              change(primary)
              search('')
            }}
          >
            Reset mixture
          </button>
        </div>
        <p>
          Hold the passing minimum at zero and vary the energy difference of
          every alternative independently. Keep all {fmt(n)} test compositions,
          including those whose alternatives leave the window.
        </p>
        <div className="sp-fields">
          <label>
            Mixture window
            <select
              value={settings.window}
              onChange={(e) => {
                const w = +e.target.value
                change({
                  ...settings,
                  window: w,
                  radius: w + settings.radius <= 50 ? settings.radius : 0,
                })
              }}
            >
              {windows.map((w) => (
                <option key={w} value={w}>
                  {w} meV/atom
                </option>
              ))}
            </select>
          </label>
          <label>
            Energy tolerance
            <select
              value={settings.radius}
              onChange={(e) => change({ ...settings, radius: +e.target.value })}
            >
              {eligible.map((b) => (
                <option key={b} value={b}>
                  ±{b} meV/atom
                </option>
              ))}
            </select>
          </label>
          <label>
            Weight rule
            <select
              value={settings.scale}
              onChange={(e) => change({ ...settings, scale: +e.target.value })}
            >
              {scales.map((s) => (
                <option key={s} value={s}>
                  {label(s)}
                </option>
              ))}
            </select>
          </label>
        </div>
        <p className="sp-note">
          The archive ends at 50 meV/atom. The window plus tolerance cannot
          exceed 50, so an omitted calculation cannot enter. Selecting 50 resets
          the tolerance to zero.
        </p>
        <div className="sp-stats" aria-live="polite">
          <Stat
            label="Mean failure weight"
            value={pct(means[1])}
            detail={pct(means[0]) + ' to ' + pct(means[2]) + ' attainable'}
          />
          <Stat
            label="Always at least 25%"
            value={fmt(atQuarter[0])}
            detail={
              fmt(atQuarter[2] - atQuarter[0]) + ' can cross the threshold'
            }
          />
          <Stat
            label="Always below 25%"
            value={fmt(n - atQuarter[2])}
            detail={fmt(n) + ' total compositions'}
          />
        </div>
        <StudyTable name="Attainable mixture outcomes">
          <table>
            <thead>
              <tr>
                <th>Outcome</th>
                <th>Minimum</th>
                <th>Nominal</th>
                <th>Maximum</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>Mean failure weight</td>
                {means.map((v, i) => (
                  <td key={i}>{pct(v)}</td>
                ))}
              </tr>
              <tr>
                <td>Any failure</td>
                {conflicts.map((v, i) => (
                  <td key={i}>{fmt(v)}</td>
                ))}
              </tr>
              <tr>
                <td>Failure weight ≥ 25%</td>
                {atQuarter.map((v, i) => (
                  <td key={i}>{fmt(v)}</td>
                ))}
              </tr>
            </tbody>
          </table>
        </StudyTable>
        <p>
          To maximize the share on failures, move failing alternatives toward
          the anchor and passing alternatives away. Reverse those moves for the
          minimum. Differences cannot drop below zero. Each row keeps its
          original pass decision.
        </p>
      </section>
      <section className="sp-panel">
        <h3>Inspect the calculation weights</h3>
        <p>
          Compositions appear in order of decreasing range width. Search narrows
          this list only. The results and export still cover the complete
          roster.
        </p>
        <div className="sp-fields">
          <label>
            Find reduced key
            <input
              type="search"
              value={query}
              onChange={(e) => {
                search(e.target.value)
                pick('')
              }}
            />
          </label>
          {chosen && (
            <label>
              Mixture composition
              <select value={chosen.key} onChange={(e) => pick(e.target.value)}>
                {page.map((r) => (
                  <option key={r.key} value={r.key}>
                    {r.key}
                  </option>
                ))}
              </select>
            </label>
          )}
        </div>
        {choices.length > 50 && (
          <div className="sp-row">
            <button
              type="button"
              className="sp-action"
              disabled={start === 0}
              onClick={() => pick(choices[start - 50].key)}
            >
              Previous 50
            </button>
            <span role="status">
              {fmt(start + 1)}–{fmt(start + page.length)} of{' '}
              {fmt(choices.length)}
            </span>
            <button
              type="button"
              className="sp-action"
              disabled={start + 50 >= choices.length}
              onClick={() => pick(choices[start + 50].key)}
            >
              Next 50
            </button>
          </div>
        )}
        {!chosen || !evidence ? (
          <p role="status">
            No matching key. Clear the search to restore the list.
          </p>
        ) : (
          <>
            <p aria-live="polite">
              <strong>
                {chosen.key} · {threshold(chosen.shares)}
              </strong>
              . Nominal failure weight {pct(chosen.shares[1])}. Attainable range{' '}
              {pct(chosen.shares[0])} to {pct(chosen.shares[2])}.
            </p>
            <svg
              ref={ref}
              style={{ width: '100%', maxWidth: 750, display: 'block' }}
              viewBox={'0 0 ' + width + ' 83'}
              role="img"
              aria-label="Attainable failure weight. The dot marks the nominal value. The dashed line marks 25 percent."
            >
              <line
                x1={x(0)}
                x2={x(1)}
                y1={35}
                y2={35}
                stroke="#dbe4e9"
                strokeWidth={6}
              />
              <line
                x1={x(chosen.shares[0])}
                x2={x(chosen.shares[2])}
                y1={35}
                y2={35}
                stroke="#00756c"
                strokeWidth={7}
                strokeLinecap="round"
              />
              <line
                x1={x(0.25)}
                x2={x(0.25)}
                y1={7}
                y2={53}
                stroke="#b34d14"
                strokeWidth={2}
                strokeDasharray="4 3"
              />
              <circle
                cx={x(chosen.shares[1])}
                cy={35}
                r={6}
                fill="#112942"
                stroke="white"
              />
              {[0, 0.25, 0.5, 0.75, 1].map((p) => (
                <text
                  key={p}
                  x={x(p)}
                  y={68}
                  textAnchor="middle"
                  fontSize={11}
                  fill="#496074"
                >
                  {pct(p, 0)}
                </text>
              ))}
            </svg>
            <p className="sp-note">
              The dot marks the nominal value. The dashed line marks 25%. The
              table shows weights before normalization. A row outside the window
              receives zero.
            </p>
            <StudyTable name="Weights by Alexandria calculation">
              <table>
                <thead>
                  <tr>
                    <th>Calculation</th>
                    <th>Screen</th>
                    <th>Relative meV/atom</th>
                    <th>Min scenario</th>
                    <th>Nominal</th>
                    <th>Max scenario</th>
                  </tr>
                </thead>
                <tbody>
                  {evidence.map((r, i) => (
                    <tr key={r[0]}>
                      <td>
                        {r[0]}
                        {i === 0 ? ' · anchor' : ''}
                      </td>
                      <td>{r[2] ? 'Pass' : 'Fail'}</td>
                      <td>{((r[1] - evidence[0][1]) * 1000).toFixed(4)}</td>
                      {[-1, 0, 1].map((side) => (
                        <td key={side}>
                          {contribution(
                            r,
                            evidence[0][1],
                            settings,
                            side,
                          ).weight.toPrecision(5)}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </StudyTable>
          </>
        )}
        <p>
          {settings.scale
            ? 'Within the window a calculation receives exp(−ΔE / ' +
              settings.scale +
              ') times the anchor weight.'
            : 'Every included row receives unit weight.'}{' '}
          Divide total failing weight by all weight in that composition, then
          average compositions equally.
        </p>
        <p>
          These are bounds under assumed tolerances. They cannot quantify
          sampling uncertainty, changes in the minimum structure, physical phase
          fractions or uncertainty in the band gaps. The 25% cutoff is
          exploratory.
        </p>
        <p className="sp-note">{credit}</p>
      </section>
    </>
  )
}
