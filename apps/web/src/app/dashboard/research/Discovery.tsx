import React, { useEffect, useMemo, useState } from 'react'
import { Export, Range, Stat, fmt, pct, save } from './common'
import { StudyTable, useStudyWidth } from './StudyViewport'
import {
  benchmark,
  defaults,
  displayFormula,
  parseFormula,
  search,
  searchPacket,
  substitutions,
  verifyDiscovery,
  discoveryReleaseSHA256,
  type Candidate,
  type DiscoveryAtlas,
  type Search,
} from './discoveryModel'

const views = ['Find candidates', 'Substitution study', 'Model checks'] as const
type View = (typeof views)[number]
const eV = (v: number) => v.toFixed(4)
const milli = (v: number) => (v * 1000).toFixed(1)
function download(study: string, packet: unknown) {
  save(
    'SPECTRA-discovery-' + study + '.json',
    JSON.stringify(packet, null, 2),
    'application/json',
  )
}

function Target({
  value,
  change,
}: {
  value: number
  change: (v: number) => void
}) {
  return (
    <Range
      label="Target formation energy"
      value={value}
      change={change}
      min={-4500}
      max={0}
      step={5}
      unit="meV/atom"
    />
  )
}

function Parity({
  result,
  settings,
  row,
}: {
  result: ReturnType<typeof search>
  settings: Search
  row: Candidate
}) {
  const { ref, width } = useStudyWidth(730)
  const [zoom, setZoom] = useState(false)
  const h = width < 420 ? 258 : 320
  const left = zoom ? 52 : 44,
    right = width - 14,
    top = 34,
    bottom = h - 44
  const target = settings.targetMeV / 1000,
    tolerance = settings.toleranceMeV / 1000
  const shortlistRadius = Math.max(
    tolerance,
    ...result.graph.map((r) =>
      Math.max(Math.abs(r.formation - target), Math.abs(r.graph - target)),
    ),
  )
  const scale = 10 ** Math.floor(Math.log10(shortlistRadius))
  const radius = (Math.ceil((shortlistRadius / scale) * 2) * scale) / 2
  const min = zoom
    ? target - radius * 1.12
    : Math.min(
        -4.5,
        target - tolerance,
        ...result.eligible.map((r) => Math.min(r.formation, r.graph)),
      ) - 0.08
  const max = zoom
    ? target + radius * 1.12
    : Math.max(
        0,
        target + tolerance,
        ...result.eligible.map((r) => Math.max(r.formation, r.graph)),
      ) + 0.08
  const ticks = zoom
    ? [target - radius, target, target + radius]
    : [-4, -3, -2, -1, 0]
  const visible = zoom
    ? result.eligible.filter(
        (r) =>
          r.graph >= min &&
          r.graph <= max &&
          r.formation >= min &&
          r.formation <= max,
      )
    : result.eligible
  const x = (v: number) => left + ((v - min) / (max - min)) * (right - left)
  const y = (v: number) => bottom - ((v - min) / (max - min)) * (bottom - top)
  return (
    <>
      <div className="sp-row">
        <h3>Predicted and recorded minima</h3>
        <button
          className="sp-link"
          type="button"
          aria-pressed={zoom}
          onClick={() => setZoom(!zoom)}
        >
          {zoom ? 'Show full range' : 'Zoom to shortlist'}
        </button>
      </div>
      <svg
        ref={ref}
        className="sp-chart sp-study-plot"
        viewBox={'0 0 ' + width + ' ' + h}
        role="img"
        aria-label={
          'Predicted versus recorded PBE formation energy for ' +
          visible.length +
          ' visible compositions. Selected ' +
          row.key +
          ' has prediction ' +
          eV(row.graph) +
          ' and recorded value ' +
          eV(row.formation) +
          ' eV per atom.'
        }
      >
        <text x={left} y={17}>
          PBE (eV/atom)
        </text>
        <rect
          x={left}
          y={top}
          width={right - left}
          height={bottom - top}
          fill="#f5f9fb"
        />
        <rect
          x={left}
          y={y(target + tolerance)}
          width={right - left}
          height={y(target - tolerance) - y(target + tolerance)}
          fill="#acebe2"
        />
        {ticks.map((t) => (
          <g key={t}>
            <path
              d={
                'M' +
                x(t) +
                ' ' +
                top +
                'V' +
                bottom +
                ' M' +
                left +
                ' ' +
                y(t) +
                'H' +
                right
              }
              stroke="#dce5eb"
            />
            <text x={x(t)} y={bottom + 17} textAnchor="middle">
              {zoom ? t.toFixed(3) : t}
            </text>
            <text x={left - 8} y={y(t) + 4} textAnchor="end">
              {zoom ? t.toFixed(3) : t}
            </text>
          </g>
        ))}
        <text x={(left + right) / 2} y={h - 4} textAnchor="middle">
          Prediction (eV/atom)
        </text>
        <line
          x1={left}
          y1={bottom}
          x2={right}
          y2={top}
          stroke="#899bb3"
          strokeDasharray="4 4"
        />
        <line
          x1={x(target)}
          x2={x(target)}
          y1={top}
          y2={bottom}
          stroke="#00756c"
          strokeDasharray="2 4"
        />
        <path
          d={visible
            .map(
              (r) =>
                'M' +
                x(r.graph).toFixed(1) +
                ' ' +
                y(r.formation).toFixed(1) +
                'h0.01',
            )
            .join('')}
          stroke="#7890a5"
          opacity={0.55}
          strokeWidth={3}
          strokeLinecap="round"
          fill="none"
        />
        {result.graph.map((r) => (
          <circle
            key={r.key}
            cx={x(r.graph)}
            cy={y(r.formation)}
            r={3.5}
            fill="#00756c"
          >
            <title>
              {displayFormula(r.key)} · {eV(r.formation)} eV/atom
            </title>
          </circle>
        ))}
        <circle
          cx={x(row.graph)}
          cy={y(row.formation)}
          r={7}
          fill="none"
          stroke="#e4860d"
          strokeWidth={2.5}
        />
      </svg>
      <div className="sp-legend">
        <span>Shortlist</span>
        <span>Perfect agreement</span>
        <span>Target band</span>
      </div>
      <p className="sp-note">
        Gray points show {fmt(visible.length)} of {fmt(result.eligible.length)}{' '}
        eligible formulas. The ring marks the selected formula. The vertical
        line marks the prediction target.
      </p>
    </>
  )
}

function CandidateSearch({
  data,
  roster,
  settings,
  change,
  study,
  selected,
  pick,
}: {
  data: DiscoveryAtlas
  roster: Candidate[]
  settings: Search
  change: (next: Search) => void
  study: (key: string) => void
  selected: string
  pick: (key: string) => void
}) {
  const result = useMemo(
    () => search(data, roster, settings),
    [data, roster, settings],
  )
  const { graph, eligible, hits, available, ridgeHits, interval } = result
  const row = graph.find((r) => r.key === selected) ?? graph[0]
  function edit(patch: Partial<Search>) {
    change({ ...settings, ...patch })
    pick('')
  }
  return (
    <>
      <section className="sp-panel">
        <div className="sp-row">
          <h3>Search held-out compositions</h3>
          <button
            className="sp-link"
            type="button"
            onClick={() => edit(defaults)}
          >
            Reset search
          </button>
        </div>
        <p>
          Rank formulas by the distance between the graph prediction and your
          target. A hit means the recorded PBE minimum falls within the chosen
          tolerance. The ridge baseline gets its own shortlist of the same size.
        </p>
        <div className="sp-fields">
          <Target
            value={settings.targetMeV}
            change={(targetMeV) => edit({ targetMeV })}
          />
          <Range
            label="Tolerance each side"
            min={1}
            max={500}
            value={settings.toleranceMeV}
            unit="meV/atom"
            change={(toleranceMeV) => edit({ toleranceMeV })}
          />
          <Range
            label="Review budget"
            min={1}
            max={100}
            value={settings.budget}
            change={(budget) => edit({ budget })}
          />
        </div>
        <div className="sp-fields">
          {(['contains', 'excludes'] as const).map((k) => (
            <label key={k}>
              {k === 'contains' ? 'Must contain' : 'Exclude element'}
              <select
                value={settings[k]}
                onChange={(e) => edit({ [k]: e.target.value })}
              >
                <option value="">No restriction</option>
                {data.elements.map((e) => (
                  <option
                    key={e}
                    disabled={
                      settings[k === 'contains' ? 'excludes' : 'contains'] === e
                    }
                  >
                    {e}
                  </option>
                ))}
              </select>
            </label>
          ))}
          <label>
            Distinct elements
            <select
              value={settings.arity}
              onChange={(e) => edit({ arity: +e.target.value })}
            >
              <option value={0}>Any count</option>
              {[1, 2, 3, 4, 5, 6, 7].map((n) => (
                <option key={n}>{n}</option>
              ))}
            </select>
          </label>
          <label>
            System coverage goal
            <select
              value={settings.level}
              onChange={(e) => edit({ level: +e.target.value })}
            >
              {data.calibration.map((c) => (
                <option key={c.level} value={c.level}>
                  {c.level}%
                </option>
              ))}
            </select>
          </label>
        </div>
        <div className="sp-stats" aria-live="polite">
          <Stat
            label="Eligible pool"
            value={fmt(eligible.length)}
            detail={fmt(available) + ' inside the target band'}
          />
          <Stat
            label="Graph hits"
            value={hits + ' / ' + graph.length}
            detail={
              graph.length
                ? pct(hits / graph.length, 1) + ' precision'
                : 'No candidates'
            }
          />
          <Stat
            label="Ridge hits"
            value={ridgeHits + ' / ' + graph.length}
            detail={
              graph.length
                ? pct(ridgeHits / graph.length, 1) + ' precision'
                : 'No candidates'
            }
          />
        </div>
        <div className="sp-row">
          <small>
            Formation energy relative to elemental references. A low value alone
            cannot establish stability against other phases.
          </small>
          <Export
            label="Export candidate search"
            action={() =>
              download(
                'search',
                searchPacket(data, roster, settings, row?.key ?? ''),
              )
            }
          />
        </div>
      </section>
      {!row ? (
        <p className="sp-warning" role="status">
          No held-out formula matches these filters. Change an element, select
          Any count or reset the search.
        </p>
      ) : (
        <>
          <div className="sp-layout">
            <section className="sp-panel">
              <Parity row={row} result={result} settings={settings} />
            </section>
            <section className="sp-panel">
              <div className="sp-row">
                <h3>{displayFormula(row.key)}</h3>
                <b>Rank {graph.indexOf(row) + 1}</b>
              </div>
              <div className="sp-score">
                <span>Graph prediction</span>
                <b>{eV(row.graph)} eV/atom</b>
                <span>{interval.level}% reference interval</span>
                <span>
                  {eV(row.graph - interval.radius)} to{' '}
                  {eV(row.graph + interval.radius)} eV/atom
                </span>
              </div>
              <p>
                Recorded PBE minimum of {eV(row.formation)} eV/atom across{' '}
                {row.n} calculations in the formation window. Absolute error
                equals {milli(Math.abs(row.graph - row.formation))} meV/atom.
              </p>
              <p>
                <code>{row.id}</code> · shard {row.shard}, row{' '}
                {fmt(row.ordinal)} (zero-based)
              </p>
              <p className="sp-note">
                The reference interval uses full chemical systems before
                ranking. Selection can change coverage.
              </p>
              <button
                type="button"
                className="sp-link"
                onClick={() => study(row.key)}
              >
                Explore substitutions →
              </button>
            </section>
          </div>
          <section className="sp-panel">
            <h3>Graph shortlist</h3>
            <p>
              Choose a formula to see its calculation ID and ensemble
              prediction. Energies are in eV/atom. Ridge values here refer to
              the graph picks.
            </p>
            <StudyTable name="Graph shortlist">
              <table>
                <thead>
                  <tr>
                    <th>Formula</th>
                    <th>Rank</th>
                    <th>Graph</th>
                    <th>Ridge</th>
                    <th>PBE</th>
                    <th>Target hit</th>
                  </tr>
                </thead>
                <tbody>
                  {graph.map((r, i) => (
                    <tr data-on={r === row} key={r.key}>
                      <td>
                        <button
                          type="button"
                          className="sp-link"
                          aria-pressed={r === row}
                          onClick={() => pick(r.key)}
                        >
                          {displayFormula(r.key)}
                        </button>
                      </td>
                      <td>{i + 1}</td>
                      <td>{eV(r.graph)}</td>
                      <td>{eV(r.ridge)}</td>
                      <td>{eV(r.formation)}</td>
                      <td>
                        {Math.abs(r.formation * 1000 - settings.targetMeV) <=
                        settings.toleranceMeV + 1e-9
                          ? 'Yes'
                          : 'No'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </StudyTable>
          </section>
        </>
      )}
    </>
  )
}

function VirtualStudy({
  data,
  formula,
  update,
  target,
  retarget,
  replace,
  select,
  ranking,
  setRanking,
}: {
  ranking: 'graph' | 'general'
  setRanking: (ranking: 'graph' | 'general') => void
  data: DiscoveryAtlas
  formula: string
  update: (v: string) => void
  target: number
  retarget: (v: number) => void
  replace: string
  select: (e: string) => void
}) {
  const support =
    ranking === 'general' && data.general ? data.general.support : data.support
  const analysis = useMemo(() => {
    try {
      const elements = parseFormula(data, formula).species.map((s) => s.element)
      return substitutions(
        data,
        formula,
        elements.includes(replace) ? replace : elements[0],
        target,
        ranking,
      )
    } catch (error) {
      return error instanceof Error ? error : new Error('Invalid composition.')
    }
  }, [data, formula, replace, target, ranking])
  const result = analysis instanceof Error ? undefined : analysis
  return (
    <>
      <section className="sp-panel">
        <h3>Predict from a chemical formula</h3>
        <p>
          Use up to seven distinct elements and positive whole-number counts.
          Each alternative replaces all atoms of one element while keeping the
          atomic ratios fixed.
        </p>
        <div className="sp-fields">
          <label>
            Starting formula
            <input
              value={formula}
              maxLength={80}
              onChange={(e) => update(e.target.value)}
              placeholder="Ga2O3"
              autoComplete="off"
              spellCheck={false}
            />
          </label>
          <label>
            Element to replace
            <select
              disabled={!result}
              value={result?.replace ?? ''}
              onChange={(e) => select(e.target.value)}
            >
              {result?.initial.species.map((s) => (
                <option key={s.element}>{s.element}</option>
              ))}
            </select>
          </label>
          {data.general && (
            <label>
              Ranking model
              <select
                value={ranking}
                onChange={(e) =>
                  setRanking(e.target.value === 'general' ? 'general' : 'graph')
                }
              >
                <option value="general">Broad PBE sample</option>
                <option value="graph">Near-direct screen</option>
              </select>
            </label>
          )}
          <Target value={target} change={retarget} />
        </div>
        {analysis instanceof Error ? (
          <p className="sp-warning" role="alert">
            {analysis.message}
          </p>
        ) : (
          <>
            <div className="sp-stats" aria-live="polite">
              <Stat
                label="Reduced formula"
                value={displayFormula(analysis.initial.key)}
                detail="Alphabetical order"
              />
              <Stat
                label="Screened · eV/atom"
                value={eV(analysis.initial.graph)}
                detail={
                  'Member range ' +
                  eV(Math.min(...analysis.initial.members)) +
                  ' to ' +
                  eV(Math.max(...analysis.initial.members))
                }
              />
              {analysis.initial.general !== null ? (
                <Stat
                  label="Broad · eV/atom"
                  value={eV(analysis.initial.general)}
                  detail="Unscreened sample"
                />
              ) : (
                <Stat
                  label="Ridge · eV/atom"
                  value={eV(analysis.initial.ridge)}
                  detail="Element fraction baseline"
                />
              )}
            </div>
            <p>
              Training support for the{' '}
              {ranking === 'general' ? 'broad' : 'near-direct'} model. The table
              checks one element fraction at a time. It cannot confirm support
              for the full composition.
            </p>
            <StudyTable name="Element support">
              <table>
                <thead>
                  <tr>
                    <th>Element</th>
                    <th>Fraction</th>
                    <th>Training range</th>
                    <th>Training formulas</th>
                    <th>In range</th>
                  </tr>
                </thead>
                <tbody>
                  {analysis.initial.species.map((s) => {
                    const [n, lo, hi] = support[s.index]
                    return (
                      <tr key={s.element}>
                        <td>{s.element}</td>
                        <td>{pct(s.fraction)}</td>
                        <td>
                          {pct(lo)} – {pct(hi)}
                        </td>
                        <td>{fmt(n)}</td>
                        <td>
                          {s.fraction < lo || s.fraction > hi ? 'No' : 'Yes'}
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </StudyTable>
          </>
        )}
        <p className="sp-warning">
          These are hypothetical formulas. They may overlap training data.
          Member spread does not give a calibrated interval.{' '}
          {data.transfer && (
            <>
              The screened model&apos;s mean absolute error rose to{' '}
              {milli(data.transfer.cohorts.noPass.mae)} meV/atom for
              compositions with no near-direct pass.{' '}
              {data.transfer.cohorts.noPass.generalMAE !== undefined && (
                <>
                  The broad model averaged{' '}
                  {milli(data.transfer.cohorts.noPass.generalMAE)} meV/atom on
                  those formulas.{' '}
                </>
              )}
            </>
          )}
          Check charge balance, structures, competing phases and synthesis
          separately.
        </p>
      </section>
      {result && (
        <section className="sp-panel">
          <div className="sp-row">
            <h3>
              {result.alternatives.length} replacements for {result.replace}
            </h3>
            <Export
              label="Export substitutions"
              action={() => download('substitution', result)}
            />
          </div>
          <p>
            Sorted by distance to the target of {(target / 1000).toFixed(3)}{' '}
            eV/atom using the {ranking === 'general' ? 'broad' : 'near-direct'}{' '}
            model. Select a formula to use it as the next starting point. The
            last column lists elements whose fractions fall outside that
            model&apos;s training ranges.
          </p>
          <StudyTable name="Virtual substitution candidates">
            <table>
              <thead>
                <tr>
                  <th>Formula</th>
                  <th>New element</th>
                  <th>Screened (eV/atom)</th>
                  {data.general && <th>Broad (eV/atom)</th>}
                  <th>Distance (meV/atom)</th>
                  <th>Outside range</th>
                </tr>
              </thead>
              <tbody>
                {result.alternatives.map((r) => (
                  <tr key={r.key}>
                    <td>
                      <button
                        type="button"
                        className="sp-link"
                        onClick={() => {
                          update(displayFormula(r.key))
                          select(r.element)
                        }}
                      >
                        {displayFormula(r.key)}
                      </button>
                    </td>
                    <td>{r.element}</td>
                    <td>{eV(r.graph)}</td>
                    {r.general !== null && <td>{eV(r.general)}</td>}
                    <td>{milli(Math.abs(r[ranking]! - target / 1000))}</td>
                    <td>
                      {(ranking === 'general'
                        ? r.generalOutside
                        : r.outside
                      ).join(', ') || '—'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </StudyTable>
        </section>
      )}
    </>
  )
}

function Validation({
  data,
  roster,
  open,
}: {
  data: DiscoveryAtlas
  roster: Candidate[]
  open: (targetMeV: number) => void
}) {
  const grid = useMemo(() => benchmark(data, roster), [data, roster])
  const { splits, metrics, gainInterval, transfer } = data
  const count = Object.values(splits).reduce((n, s) => n + s.calculations, 0)
  const n = Object.values(splits).reduce((sum, s) => sum + s.compositions, 0)
  return (
    <>
      <section className="sp-panel">
        <div className="sp-row">
          <h3>Held-out test errors</h3>
          <Export
            label="Export model and checks"
            action={() => download('model', data)}
          />
        </div>
        <p>
          Each of the {fmt(n)} compositions has at least two PBE calculations
          within 50 meV/atom of its recorded minimum. At least one passes the
          near-direct screen. This study includes {fmt(count)} calculations.
          Each formula contributes one target.
        </p>
        <StudyTable name="Test error in meV per atom">
          <table>
            <thead>
              <tr>
                <th>Estimator</th>
                <th>MAE</th>
                <th>RMSE</th>
                <th>Bias</th>
              </tr>
            </thead>
            <tbody>
              {(['median', 'ridge', 'graph'] as const).map((k, i) => (
                <tr key={k}>
                  <td>
                    {
                      [
                        'Training median',
                        'Ridge on fractions',
                        'Graph ensemble',
                      ][i]
                    }
                  </td>
                  <td>{milli(metrics[k].mae)}</td>
                  <td>{milli(metrics[k].rmse)}</td>
                  <td>{milli(metrics[k].bias)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </StudyTable>
        <p>
          Errors are in meV/atom. Bias is prediction minus PBE. The graph
          reduced mean absolute error by{' '}
          {milli(metrics.ridge.mae - metrics.graph.mae)} meV/atom relative to
          ridge. A paired bootstrap over 2,000 resamples of whole test systems
          gives a 95% interval of {milli(gainInterval[0])} to{' '}
          {milli(gainInterval[1])} meV/atom with the trained weights fixed.
        </p>
      </section>
      <section className="sp-panel">
        <div className="sp-row">
          <h3>Inverse search across 17 targets</h3>
          <Export
            label="Export target comparison"
            action={() => download('grid', grid)}
          />
        </div>
        <p>
          Each ranking selects 20 formulas at each target. A hit is within 50
          meV/atom of its target in the recorded PBE data. A formula may appear
          on several lists. Select a target to reopen that search with all
          filters cleared.
        </p>
        <div className="sp-fields">
          <div className="sp-stats">
            <Stat
              label="Graph hits"
              value={grid.graphHits + ' / ' + grid.decisions}
            />
            <Stat
              label="Ridge hits"
              value={grid.ridgeHits + ' / ' + grid.decisions}
            />
            <Stat
              label="Uniform draws"
              value={grid.expectedHits.toFixed(1)}
              detail="Expected hits"
            />
          </div>
        </div>
        <StudyTable name="Fixed target comparison">
          <table>
            <thead>
              <tr>
                <th>Target (eV/atom)</th>
                <th>Available</th>
                <th>Graph hits</th>
                <th>Ridge hits</th>
                <th>Expected at random</th>
              </tr>
            </thead>
            <tbody>
              {grid.windows.map((w) => (
                <tr key={w.targetMeV}>
                  <td>
                    <button
                      type="button"
                      className="sp-link"
                      onClick={() => open(w.targetMeV)}
                    >
                      {(w.targetMeV / 1000).toFixed(3)}
                    </button>
                  </td>
                  <td>{fmt(w.available)}</td>
                  <td>{w.hits}</td>
                  <td>{w.ridgeHits}</td>
                  <td>{w.random.toFixed(2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </StudyTable>
        <p className="sp-note">
          All targets reuse the same held-out pool. Uniform draws sample without
          replacement within a target. Sparse target bands cap the number of
          possible hits.
        </p>
      </section>
      <section className="sp-panel">
        <h3>Calibration by chemical system</h3>
        <p>
          For each calibration element set, take the largest absolute prediction
          error across all its selected compositions. A finite-sample quantile
          of those maxima supplies the interval radius. A system counts as
          covered only when every recorded minimum lies inside its interval.
        </p>
        <StudyTable name="System uncertainty calibration">
          <table>
            <thead>
              <tr>
                <th>Goal</th>
                <th>Radius (meV/atom)</th>
                <th>Test systems</th>
                <th>System coverage</th>
                <th>Formula coverage</th>
              </tr>
            </thead>
            <tbody>
              {data.calibration.map((c) => (
                <tr key={c.level}>
                  <td>{c.level}%</td>
                  <td>±{milli(c.radius)}</td>
                  <td>
                    {fmt(c.systems)} / {fmt(splits.test.systems)}
                  </td>
                  <td>{pct(c.systems / splits.test.systems)}</td>
                  <td>{pct(c.rows / splits.test.compositions)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </StudyTable>
        <p>
          Coverage depends on comparable systems in calibration and use. Related
          chemistries may span partitions. A filtered shortlist, a new
          experimental system or a substitution can have very different errors.
        </p>
      </section>
      {transfer && (
        <section className="sp-panel">
          <h3>What changes outside the selected screen?</h3>
          <p>
            Replaying {fmt(transfer.counts.calculations)} Alexandria records
            gives {fmt(transfer.counts.heldOut)} held-out compositions before
            exclusions. The same frozen models and interval radii were applied
            to all supported test formulas. Coverage here counts individual
            formulas.
          </p>
          <StudyTable name="Transfer beyond the near-direct screen">
            <table>
              <thead>
                <tr>
                  <th>50 meV/atom window</th>
                  <th>Formulas</th>
                  <th>Screened MAE</th>
                  {data.general && <th>Broad MAE</th>}
                  <th>Ridge MAE</th>
                  <th>Screened 90% coverage</th>
                  {data.general && <th>Broad 90% coverage</th>}
                </tr>
              </thead>
              <tbody>
                {(['selected', 'single', 'noPass'] as const).map((k, i) => {
                  const c = transfer.cohorts[k]
                  return (
                    <tr key={k}>
                      <td>
                        {
                          [
                            '2+ rows, any pass',
                            '1 row, passes',
                            'No passing row',
                          ][i]
                        }
                      </td>
                      <td>{fmt(c.n)}</td>
                      <td>{milli(c.mae)}</td>
                      {c.generalMAE !== undefined && (
                        <td>{milli(c.generalMAE)}</td>
                      )}
                      <td>{milli(c.ridgeMAE)}</td>
                      <td>{pct(c.inside[1] / c.n)}</td>
                      {c.generalInside90 !== undefined && (
                        <td>{pct(c.generalInside90 / c.n)}</td>
                      )}
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </StudyTable>
          <p>
            Mean absolute errors are in meV/atom. Exclusions cover{' '}
            {fmt(transfer.counts.missingFormation)} formulas missing a formation
            energy, {fmt(transfer.counts.unknownScreen)} with incomplete screen
            data and {fmt(transfer.counts.unsupported)} outside the element
            vocabulary or count limit.
          </p>
          {data.general &&
            transfer.systems !== undefined &&
            transfer.generalSystems90 !== undefined && (
              <p>
                After seeing the drop in transfer accuracy, we trained a
                separate network on a sample of{' '}
                {fmt(data.general.splits.train.compositions)} formulas with no
                near-direct filter. We selected the epoch on{' '}
                {fmt(data.general.splits.validation.compositions)} other
                formulas and calibrated on{' '}
                {fmt(data.general.splits.calibration.systems)} further systems.
                The 90% radius of {milli(data.general.radius90)} meV/atom
                covered all tested compositions in{' '}
                {pct(transfer.generalSystems90 / transfer.systems)} of{' '}
                {fmt(transfer.systems)} systems. This comparison is exploratory
                because it reuses the original test partition.
              </p>
            )}
          <p className="sp-warning">
            The no-pass cohort tests a change in sample selection within the
            same database. These calculations provide no independent
            experimental validation.
          </p>
        </section>
      )}
      <section className="sp-panel">
        <h3>Fitting and reproducibility</h3>
        <p>
          Each node represents one element. Its message is the sum of other
          element embeddings weighted by atomic fraction. Three independently
          initialized networks pool node outputs and average their energy
          predictions. Site coordinates, lattice parameters, gap and hull labels
          never enter inference.
        </p>
        <StudyTable name="Chemical system splits">
          <table>
            <thead>
              <tr>
                <th>Partition</th>
                <th>Systems</th>
                <th>Formulas</th>
                <th>Calculations</th>
              </tr>
            </thead>
            <tbody>
              {(['train', 'validation', 'calibration', 'test'] as const).map(
                (k, i) => (
                  <tr key={k}>
                    <td>
                      {
                        [
                          'Fitting',
                          'Epoch selection',
                          'Interval calibration',
                          'Testing',
                        ][i]
                      }
                    </td>
                    <td>{fmt(splits[k].systems)}</td>
                    <td>{fmt(splits[k].compositions)}</td>
                    <td>{fmt(splits[k].calculations)}</td>
                  </tr>
                ),
              )}
            </tbody>
          </table>
        </StudyTable>
        <p>
          All formulas containing the same set of elements share one partition.
          Validation selected epochs{' '}
          {data.networks.map((m) => m.epoch).join(', ')} for seeds{' '}
          {data.networks.map((m) => m.seed).join(', ')} respectively.
        </p>
        <p>
          Verified release SHA-256 <code>{discoveryReleaseSHA256}</code>
        </p>
        <p>
          Screened ensemble SHA-256 <code>{data.modelSHA256}</code>
        </p>
        {data.general && (
          <p>
            Broad network SHA-256 <code>{data.general.modelSHA256}</code>
          </p>
        )}
      </section>
    </>
  )
}

type CheckedStudy = Awaited<ReturnType<typeof verifyDiscovery>>

export function Discovery({ data }: { data: DiscoveryAtlas }) {
  const [check, report] = useState<{
    source: DiscoveryAtlas
    study: CheckedStudy | null
  }>()
  useEffect(() => {
    let live = true
    void verifyDiscovery(data).then(
      (study) => {
        if (live) report({ source: data, study })
      },
      () => {
        if (live) report({ source: data, study: null })
      },
    )
    return () => {
      live = false
    }
  }, [data])
  if (!check || check.source !== data)
    return (
      <p role="status">Checking Discovery models and held-out predictions…</p>
    )
  if (!check.study)
    return (
      <p role="alert" className="sp-warning">
        {globalThis.crypto?.subtle
          ? 'Discovery verification failed. Reload the released atlas before using its predictions.'
          : 'This browser needs Web Crypto to check Discovery. Use HTTPS, localhost or the offline Studio.'}
      </p>
    )
  return <DiscoveryStudy {...check.study} />
}

function DiscoveryStudy({ data, roster }: CheckedStudy) {
  const [view, show] = useState<View>('Find candidates')
  const [settings, change] = useState<Search>(defaults)
  const [formula, update] = useState('Ga2O3')
  const [selected, pick] = useState('')
  const [replace, select] = useState('')
  const [ranking, setRanking] = useState<'graph' | 'general'>(
    data.general ? 'general' : 'graph',
  )
  return (
    <>
      <div className="sp-heading">
        <div>
          <h2>Formation energy by composition</h2>
          <p>
            Explore the lowest recorded PBE formation energy per atom.
            Composition alone cannot distinguish different crystal structures.
          </p>
        </div>
      </div>
      <div className="sp-segment" role="group" aria-label="Discovery studies">
        {views.map((v) => (
          <button
            type="button"
            key={v}
            aria-pressed={view === v}
            onClick={() => show(v)}
          >
            {v}
          </button>
        ))}
      </div>
      {view === 'Find candidates' && (
        <CandidateSearch
          data={data}
          roster={roster}
          settings={settings}
          selected={selected}
          pick={pick}
          change={change}
          study={(key) => {
            update(displayFormula(key))
            select('')
            show('Substitution study')
          }}
        />
      )}
      {view === 'Substitution study' && (
        <VirtualStudy
          data={data}
          formula={formula}
          replace={replace}
          select={select}
          ranking={ranking}
          setRanking={setRanking}
          update={update}
          target={settings.targetMeV}
          retarget={(targetMeV) => change({ ...settings, targetMeV })}
        />
      )}
      {view === 'Model checks' && (
        <Validation
          data={data}
          roster={roster}
          open={(targetMeV) => {
            pick('')
            change({ ...defaults, targetMeV })
            show('Find candidates')
          }}
        />
      )}
      <p className="sp-note">{data.credit}</p>
    </>
  )
}
