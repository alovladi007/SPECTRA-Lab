import React, { useState } from 'react'
import { Export, fmt, pct, save, Stat } from './common'
import { StudyTable } from './StudyViewport'

export type Metric = {
  n: number
  positive: number
  mean: number
  brier: number
  logLoss: number
}
type Estimate = [number, number, number]
type Group = {
  roster: string
  model: Metric
  constant: Metric
  spaceGroup: Metric
  gain: Estimate
  systems: number
  mixtures: Estimate[]
}
type Cell = { window: number; all: Group; common: Group; new: Group | null }
export type PhaseTransferData = {
  modelHash: string
  database: string
  cells: Cell[]
  methods: string[]
  credit: string
}

const groups = {
  all: 'All eligible at each window',
  common: 'Eligible at every window',
  new: 'Eligible here but absent at 50',
}
type Cohort = keyof typeof groups
const f = (v: number) => v.toFixed(4)
const interval = (v: Estimate) => f(v[1]) + ' to ' + f(v[2])

export function PhaseTransfer({ data }: { data: PhaseTransferData }) {
  const [windowSize, choose] = useState(25)
  const [cohort, change] = useState<Cohort>('all')
  const [method, weight] = useState(0)
  const cells = data.cells.filter((c) => c[cohort])
  const cell = cells.find((c) => c.window === windowSize) ?? cells[0]
  const r = cell[cohort]!
  const mix = r.mixtures[method]
  function download() {
    save(
      'SPECTRA-phase-transfer.json',
      JSON.stringify(
        {
          schema: 'spectra.phase-transfer.v1',
          selection: { window: cell.window, cohort, method },
          units:
            'meV/atom. Estimates give mean, lower and upper 95% cluster bootstrap limits.',
          study: data,
        },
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
          <h2>Eligible cohorts</h2>
          <p>
            Does the frozen model transfer when every composition must have an
            alternative in range?
          </p>
        </div>
        <Export label="Export cohort study" action={download} />
      </div>
      <section className="sp-panel">
        <h3>Choose the comparison</h3>
        <p>
          Each test composition has a unique lowest-energy calculation that
          passes the near-direct screen. A conflict means at least one
          alternative fails. Predictions and both controls stay fixed at their
          50 meV/atom fit.
        </p>
        <div className="sp-fields">
          <label>
            Test cohort
            <select
              value={cohort}
              onChange={(e) => {
                const group = e.target.value as Cohort
                change(group)
                if (!cell[group]) choose(100)
              }}
            >
              {(Object.keys(groups) as Cohort[]).map((k) => (
                <option key={k} value={k}>
                  {groups[k]}
                </option>
              ))}
            </select>
          </label>
          <label>
            Cohort window
            <select
              value={cell.window}
              onChange={(e) => choose(+e.target.value)}
            >
              {cells.map((c) => (
                <option key={c.window} value={c.window}>
                  {c.window} meV/atom
                </option>
              ))}
            </select>
          </label>
        </div>
        <div className="sp-stats" aria-live="polite">
          <Stat
            label="Observed conflicts"
            value={pct(r.model.positive / r.model.n)}
            detail={fmt(r.model.positive) + ' of ' + fmt(r.model.n)}
          />
          <Stat
            label="Mean prediction"
            value={pct(r.model.mean)}
            detail={fmt(r.systems) + ' element sets'}
          />
          <Stat
            label="Brier gain"
            value={f(r.gain[0])}
            detail={'95% interval ' + interval(r.gain)}
          />
        </div>
        <p>
          Positive gain favors the anchor model over space-group frequency. The
          primary comparisons use all eligible compositions at 25 and 100
          meV/atom. Other comparisons are exploratory.
        </p>
        {cell.window > 50 && (
          <p className="sp-note">
            The hull limit stays at 50 meV/atom as the formation window widens.
            A conflict can come entirely from that limit even if every
            calculation passes both gap criteria.
            {cell.window === 100 && cohort === 'new' && (
              <>
                {' '}
                All 265 families here fail the hull limit. Of these, 111 fail
                only that limit and 154 also have an electronic failure.
              </>
            )}
            {cell.window === 100 && cohort === 'all' && (
              <>
                {' '}
                At this window, 240 families fail only the hull limit, 574 fail
                only the gap criteria and 505 fail both.
              </>
            )}
          </p>
        )}
        <StudyTable name="Eligible prediction errors">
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
              {[r.model, r.spaceGroup, r.constant].map((m, i) => (
                <tr key={i}>
                  <td>
                    {['Anchor model', 'Space group', 'Training prevalence'][i]}
                  </td>
                  <td>{pct(m.mean)}</td>
                  <td>{f(m.brier)}</td>
                  <td>{f(m.logLoss)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </StudyTable>
      </section>
      <section className="sp-panel">
        <h3>How much weight falls on failing calculations?</h3>
        <div className="sp-fields">
          <label>
            Calculation weights
            <select value={method} onChange={(e) => weight(+e.target.value)}>
              {data.methods.map((name, i) => (
                <option key={name} value={i}>
                  {name}
                </option>
              ))}
            </select>
          </label>
        </div>
        <p aria-live="polite">
          <strong>{pct(mix[0])}</strong> mean failure weight at {cell.window}{' '}
          meV/atom (95% interval {pct(mix[1])} to {pct(mix[2])}).
        </p>
        <p>
          {method === 0
            ? 'All calculations count equally.'
            : method === 1
              ? 'Each space group gets the same total weight, divided equally among its calculations.'
              : 'A row receives exp(−ΔE / scale) times the minimum-energy weight.'}{' '}
          Normalize within each composition including the minimum, then average
          compositions equally. Calculations can duplicate structures. These
          weights do not estimate physical phase fractions.
        </p>
        <StudyTable name="Eligible window results">
          <table>
            <thead>
              <tr>
                <th>meV/atom</th>
                <th>Compositions</th>
                <th>Conflicts</th>
                <th>Gain</th>
                <th>95% interval</th>
                <th>Failure weight</th>
              </tr>
            </thead>
            <tbody>
              {cells.map((c) => {
                const g = c[cohort]!
                return (
                  <tr key={c.window}>
                    <td>
                      {c === cell ? (
                        <strong>{c.window} · selected</strong>
                      ) : (
                        c.window
                      )}
                    </td>
                    <td>{fmt(g.model.n)}</td>
                    <td>{fmt(g.model.positive)}</td>
                    <td>{f(g.gain[0])}</td>
                    <td>{interval(g.gain)}</td>
                    <td>{pct(g.mixtures[method][0])}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </StudyTable>
        <p className="sp-note">
          Intervals use 2,000 resamples of whole element sets. Windows share
          observations. The intervals exclude training uncertainty and errors in
          the underlying PBE calculations.
        </p>
        <details>
          <summary>Trace this cohort to source calculations</summary>
          <p>
            Use Export cohort study and the pinned Alexandria index. Run this
            command from the repository root with a new CSV filename.
          </p>
          <p style={{ overflowWrap: 'anywhere' }}>
            <code>
              python -m research.replay_phase_transfer
              SPECTRA-phase-transfer.json --database alexandria.sqlite --csv
              cohort.csv
            </code>
          </p>
          <p>
            The CSV covers {fmt(r.model.n)} compositions at {cell.window}{' '}
            meV/atom. Sum failure contributions within each composition, then
            average across compositions. Use just the anchor rows for Brier
            scores.
          </p>
          <p className="sp-note" style={{ overflowWrap: 'anywhere' }}>
            Roster SHA-256 {r.roster}
          </p>
        </details>
        <p className="sp-note">{data.credit}</p>
      </section>
    </>
  )
}
