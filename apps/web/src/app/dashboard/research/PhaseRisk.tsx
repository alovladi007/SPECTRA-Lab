import React, { useState } from 'react'
import { Export, fmt, pct, save, Stat, Reference } from './common'
import { StudyTable, useStudyWidth } from './StudyViewport'
import {
  inspect,
  labels,
  packet,
  summarize,
  type Selection,
  type RiskAtlas,
} from './phaseRiskModel'

const rate = (n: number | null) => (n === null ? '—' : pct(n, 1))
const value = (n: number | null, k = 4) => (n === null ? '—' : n.toFixed(k))
const display = (s: string) =>
  s.replace(/1(?=[A-Z]|$)/g, (v, offset, src) =>
    /\d/.test(src[offset - 1]) ? v : '',
  )

export function PhaseRisk({ data }: { data: RiskAtlas }) {
  const [screen, choose] = useState(0),
    [bin, filter] = useState(-1),
    [step, move] = useState(4)
  const [kind, view] = useState<Selection>('mixed'),
    [selected, pick] = useState('')
  const series = summarize(data, screen, bin),
    active = series[step],
    rule = data.screens[screen]
  const keys = active.examples[kind],
    key = keys.includes(selected) ? selected : (keys[0] ?? '')
  const rows = key ? inspect(data.examples[key], rule, active.window) : []
  const { ref, width } = useStudyWidth(750)
  const x = (i: number) => 33 + (i * (width - 53)) / (series.length - 1)
  const y = (p: number) => 176 - 150 * p
  const total = active.counts.reduce((a, b) => a + b, 0)
  function download() {
    save(
      'SPECTRA-phase-risk.json',
      JSON.stringify(packet(data, screen, bin, step, kind, key), null, 2),
      'application/json',
    )
  }
  return (
    <>
      <div className="sp-heading">
        <div>
          <h2>Phase sensitivity</h2>
          <p>
            Does a semiconductor screen still pass when nearby structures enter
            the comparison?
          </p>
        </div>
        <Export label="Export phase study" action={download} />
      </div>
      <section className="sp-panel">
        <div className="sp-row">
          <h3>Screen a composition</h3>
          <small>
            {fmt(data.totals.rows)} PBE calculations ·{' '}
            {fmt(data.totals.compositions)} compositions
          </small>
        </div>
        <div className="sp-fields">
          <label>
            Screening rule
            <select value={screen} onChange={(e) => choose(+e.target.value)}>
              {data.screens.map(([name], i) => (
                <option key={i} value={i}>
                  {name}
                </option>
              ))}
            </select>
          </label>
          <label>
            Elements in formula
            <select value={bin} onChange={(e) => filter(+e.target.value)}>
              <option value={-1}>All compositions</option>
              {data.bins.map((b, i) => (
                <option key={i} value={i}>
                  {b}
                </option>
              ))}
            </select>
          </label>
          <label>
            Energy above minimum
            <select value={step} onChange={(e) => move(+e.target.value)}>
              {data.windows.map((w, i) => (
                <option key={i} value={i}>
                  {w} meV/atom
                </option>
              ))}
            </select>
          </label>
        </div>
        <p>
          Fundamental gap{' '}
          {rule[2] === null ? '≥ ' + rule[1] : rule[1] + '–' + rule[2]} eV ·
          reported hull 0–{rule[3] * 1000} meV/atom ·{' '}
          {rule[4] === null
            ? 'any direct gap'
            : 'direct minus fundamental gap 0–' + rule[4] * 1000 + ' meV'}
          .
        </p>
        <p>
          Start with the lowest formation energy for each reduced composition.
          Include all calculations within the selected window before applying
          any screen. Energy ties count together.
        </p>
      </section>
      <div className="sp-layout">
        <section className="sp-panel">
          <h3>How often do alternatives disagree?</h3>
          <div className="sp-stats" aria-live="polite">
            <Stat
              label="Mixed outcomes"
              value={rate(active.conflicts)}
              detail={
                fmt(active.mixed) +
                ' of ' +
                fmt(active.alternatives) +
                ' comparisons'
              }
            />
            <Stat
              label="All pass, 2+ rows"
              value={fmt(active.agree)}
              detail={fmt(active.multiGroup) + ' span multiple space groups'}
            />
            <Stat
              label="One pass alone"
              value={fmt(active.single)}
              detail="No alternative in range"
            />
          </div>
          <svg
            ref={ref}
            style={{ width: '100%', maxWidth: 750, display: 'block' }}
            viewBox={'0 0 ' + width + ' 215'}
            role="img"
            aria-label="Mixed outcome share across energy windows. Exact counts follow in the table."
          >
            {[0, 0.25, 0.5, 0.75, 1].map((v) => (
              <g key={v}>
                <text
                  x={27}
                  y={y(v) + 4}
                  fontSize={10}
                  fill="#496074"
                  textAnchor="end"
                >
                  {v * 100}%
                </text>
                <line
                  x1={33}
                  y1={y(v)}
                  x2={width - 16}
                  y2={y(v)}
                  stroke="#dbe4e9"
                />
              </g>
            ))}
            {series.map((r, i) => {
              const prev = series[i - 1]?.conflicts
              return (
                <g key={i}>
                  {i === step && (
                    <line
                      x1={x(i)}
                      x2={x(i)}
                      y1={18}
                      y2={178}
                      stroke="#536f83"
                      strokeDasharray="4 3"
                    />
                  )}
                  {r.conflicts !== null && (
                    <>
                      {prev != null && (
                        <line
                          x1={x(i - 1)}
                          x2={x(i)}
                          y1={y(prev)}
                          y2={y(r.conflicts)}
                          stroke="#00756c"
                          strokeWidth={2.5}
                        />
                      )}
                      <circle
                        cx={x(i)}
                        cy={y(r.conflicts)}
                        r={i === step ? 6 : 4}
                        fill={i === step ? '#112942' : '#00756c'}
                      >
                        <title>
                          {r.window} meV/atom · {rate(r.conflicts)}
                        </title>
                      </circle>
                    </>
                  )}
                  <text
                    x={x(i)}
                    y={192}
                    textAnchor="middle"
                    fontSize={10}
                    fill="#496074"
                  >
                    {r.window}
                  </text>
                  <rect
                    x={x(i) - (width - 53) / 16}
                    y={16}
                    width={(width - 53) / 8}
                    height={181}
                    fill="transparent"
                    style={{ cursor: 'pointer' }}
                    onClick={() => move(i)}
                  />
                </g>
              )
            })}
          </svg>
          <small>
            Energy window in meV/atom. Equal spacing shows the nine tested
            settings. A missing point means there were no comparisons.
          </small>
          <p>
            The denominator includes compositions with at least two calculations
            and at least one pass, with complete decisions. A mixed result has
            both a pass and a failure. The denominator changes with the window.
          </p>
        </section>
        <section className="sp-panel">
          <h3>{fmt(total)} compositions</h3>
          <p>At {active.window} meV/atom</p>
          <StudyTable name="Composition outcomes">
            <table>
              <thead>
                <tr>
                  <th>Outcome</th>
                  <th>Count</th>
                </tr>
              </thead>
              <tbody>
                {labels.map((label, i) => (
                  <tr key={i}>
                    <td>{label}</td>
                    <td>{fmt(active.counts[i])}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </StudyTable>
          <p>
            {fmt(active.passes)} of {fmt(active.rows)} included calculation rows
            pass.
          </p>
          <p className="sp-note">
            A missing formation energy makes the entire composition unknown.
            Missing required screening fields also give an unknown outcome when
            in range.
          </p>
        </section>
      </div>
      <section className="sp-panel">
        <h3>Follow a change in decision</h3>
        <p>
          Choose a window to compare it with the previous setting. “New
          conflict” counts previously unanimous passes, including single
          calculations, that gain a failure.
        </p>
        <StudyTable name="Energy window decisions">
          <table>
            <thead>
              <tr>
                <th>meV/atom</th>
                <th>One pass alone</th>
                <th>All pass (2+)</th>
                <th>Mixed</th>
                <th>Mixed share</th>
                <th>New conflict</th>
              </tr>
            </thead>
            <tbody>
              {series.map((r, i) => (
                <tr data-on={i === step} key={i}>
                  <td>
                    <button
                      className="sp-link"
                      aria-label={'Inspect ' + r.window + ' meV window'}
                      aria-pressed={i === step}
                      onClick={() => move(i)}
                    >
                      {r.window}
                    </button>
                  </td>
                  <td>{fmt(r.single)}</td>
                  <td>{fmt(r.agree)}</td>
                  <td>{fmt(r.mixed)}</td>
                  <td>{rate(r.conflicts)}</td>
                  <td>{r.newlyMixed === null ? '—' : fmt(r.newlyMixed)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </StudyTable>
        {step > 0 ? (
          <details>
            <summary>
              All transitions from {series[step - 1].window} to {active.window}{' '}
              meV/atom
            </summary>
            <StudyTable name="Outcome transitions">
              <table>
                <thead>
                  <tr>
                    <th>Before → after</th>
                    {labels.map((l) => (
                      <th key={l}>{l}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {active.transitions.map((row, i) => (
                    <tr key={i}>
                      <td>{labels[i]}</td>
                      {row.map((n, j) => (
                        <td key={j}>{fmt(n)}</td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </StudyTable>
          </details>
        ) : (
          <small>The minimum is the first window.</small>
        )}
      </section>
      <section className="sp-panel">
        <div className="sp-row">
          <h3>Inspect the evidence</h3>
          <div className="sp-segment">
            {(['mixed', 'agree'] as const).map((k) => (
              <button key={k} aria-pressed={k === kind} onClick={() => view(k)}>
                {k === 'agree' ? 'All pass (2+)' : 'Mixed outcomes'}
              </button>
            ))}
          </div>
        </div>
        <p>
          Up to three examples per element count, ranked by distinct space
          groups and then by row count. This favors well-sampled compositions.
        </p>
        {key ? (
          <>
            <div className="sp-fields">
              <label>
                Example composition
                <select value={key} onChange={(e) => pick(e.target.value)}>
                  {keys.map((k) => (
                    <option key={k} value={k}>
                      {display(k)}
                    </option>
                  ))}
                </select>
              </label>
            </div>
            <p>
              <b>{display(key)}</b> · {rows.filter((r) => r.inside).length}{' '}
              calculations inside the window. Shaded rows are included. Later
              rows show what would enter by 200 meV/atom.
            </p>
            <StudyTable name="Calculation evidence">
              <table>
                <thead>
                  <tr>
                    <th>Alexandria ID</th>
                    <th>SG</th>
                    <th>ΔE (meV/atom)</th>
                    <th>Gap (eV)</th>
                    <th>Direct (eV)</th>
                    <th>Hull (meV/atom)</th>
                    <th>Screen</th>
                    <th>Shard / row</th>
                  </tr>
                </thead>
                <tbody>
                  {rows.map((r) => (
                    <tr key={r.id} data-on={r.inside}>
                      <td>{r.id}</td>
                      <td>{r.sg}</td>
                      <td>{value(r.relative, 3)}</td>
                      <td>{value(r.gap)}</td>
                      <td>{value(r.direct)}</td>
                      <td>
                        {value(r.hull === null ? null : r.hull * 1000, 3)}
                      </td>
                      <td>{r.inside ? r.result : 'Outside'}</td>
                      <td>
                        {r.shard} / {r.ordinal}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </StudyTable>
          </>
        ) : (
          <p role="status">
            No examples in this group. Try a wider energy window or another
            outcome.
          </p>
        )}
        <p className="sp-warning">
          Calculations can repeat a structure. Agreement across listed
          calculations does not establish a distinct phase, an experimental gap
          or device performance.
        </p>
        <p className="sp-note">
          <Reference href="https://alexandria.icams.rub.de/data/pbe/2025.07.02/">
            Alexandria source files
          </Reference>{' '}
          · {data.credit} Shards and rows start at zero. Display values are
          rounded after screening.
        </p>
      </section>
    </>
  )
}
