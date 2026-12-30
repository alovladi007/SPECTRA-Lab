import React, { useMemo, useRef, useState } from 'react'
import { Export, Stat, save } from './common'
import { StudyTable, useStudyWidth } from './StudyViewport'
import { caution, packet, type Stack, type Study } from './tcadModel'
import {
  capColumn,
  capColumns,
  compareCV,
  comparisonPacket,
  maxBytes,
  parseCV,
  type SweepComparison,
} from './tcadCompare'

const number = (v: number, digits = 5) =>
  Number(v.toPrecision(digits)).toString()
const cap = (v: number) => number(1000 * v)
const range = (v: number[]) => number(v[0]) + ' to ' + number(v[1]) + ' V'
const unit = 'fF/µm²'
const name = {
  forward: 'Forward ↑',
  reverse: 'Reverse ↓',
  constant: 'Single bias',
}
type Comparison = ReturnType<typeof compareCV>

function ResidualPlot({
  pass,
  study,
}: {
  pass: SweepComparison
  study: Study
}) {
  const { ref, width } = useStudyWidth(960)
  const points = pass.rows.filter((r) => r.estimate)
  const grid = study.rows
  const values = [
    ...grid.map((r) => r.cap_F_m2),
    ...points.map((r) => r.measured_F_m2),
  ]
  const low = Math.min(0, ...values),
    high = Math.max(...values)
  const peak = Math.max(...points.map((r) => Math.abs(r.residual_F_m2!)))
  const minV = grid[0].gateV,
    maxV = grid[grid.length - 1].gateV
  const left = 66,
    right = width - 22
  const x = (v: number) => left + ((v - minV) / (maxV - minV)) * (right - left)
  const y = (v: number) => 185 - ((v - low) / (high - low)) * 150
  const residualY = (v: number) => 287 - (peak === 0 ? 0 : v / peak) * 50
  const ticks = width < 400 ? 2 : width < 600 ? 4 : 6
  function horizontal(v: number, pos: number, baseline = false) {
    return (
      <g key={pos}>
        <line
          x1={left}
          x2={right}
          y1={pos}
          y2={pos}
          stroke={baseline ? '#70869a' : '#dbe4e9'}
          strokeDasharray={baseline ? '4 3' : undefined}
        />
        <text x={left - 7} y={pos + 4} textAnchor="end">
          {number(v * 1000, 3)}
        </text>
      </g>
    )
  }
  return (
    <>
      <svg
        ref={ref}
        className="sp-chart sp-study-plot"
        role="img"
        aria-label="Measured and simulated capacitance with signed residuals"
        viewBox={'0 0 ' + width + ' 395'}
      >
        <text x={left} y={16}>
          C / A ({unit})
        </text>
        {[low, (low + high) / 2, high].map((v) => horizontal(v, y(v)))}
        <text x={left} y={218}>
          Residual ({unit})
        </text>
        {(peak ? [-peak, 0, peak] : [0]).map((v) =>
          horizontal(v, residualY(v), v === 0),
        )}
        <polyline
          points={grid.map((r) => x(r.gateV) + ',' + y(r.cap_F_m2)).join(' ')}
          fill="none"
          stroke="#00756c"
          strokeWidth={2.5}
          strokeLinejoin="round"
        />
        {points.map((r) => (
          <g
            key={r.line}
            fill={r.repeats > 1 ? 'white' : '#405c8e'}
            stroke={r.estimate?.caution ? '#ab6800' : '#405c8e'}
            strokeWidth={1.5}
          >
            <title>
              Line {r.line} · {number(r.gateV)} V · {cap(r.measured_F_m2)}{' '}
              {unit} · residual {cap(r.residual_F_m2!)} {unit}
            </title>
            <circle cx={x(r.gateV)} cy={y(r.measured_F_m2)} r={3} />
            <circle cx={x(r.gateV)} cy={residualY(r.residual_F_m2!)} r={3} />
          </g>
        ))}
        {Array.from({ length: ticks + 1 }, (_, i) => {
          const v = minV + ((maxV - minV) * i) / ticks
          return (
            <text key={i} x={x(v)} y={361} textAnchor="middle">
              {v.toFixed(2)}
            </text>
          )
        })}
        <text x={(left + right) / 2} y={385} textAnchor="middle">
          Gate bias (V)
        </text>
      </svg>
      <div className="sp-legend">
        <span>Simulated</span>
        <div style={{ color: '#405c8e' }}>● Measured</div>
        {pass.repeatedRows > 0 && <div>○ Repeated bias</div>}
        {pass.cautionRows > 0 && (
          <div style={{ color: '#8a5204' }}>
            Amber outline · Boltzmann caution
          </div>
        )}
      </div>
    </>
  )
}

function ResidualTable({ pass }: { pass: SweepComparison }) {
  const [filter, setFilter] = useState('all')
  const [page, go] = useState(0)
  const rows = pass.rows.filter(
    (r) =>
      filter === 'all' ||
      (filter === 'outside' && !r.estimate) ||
      (filter === 'repeated' && r.repeats > 1),
  )
  const size = 10
  const current = Math.min(page, Math.max(0, Math.ceil(rows.length / size) - 1))
  const first = current * size
  return (
    <>
      <div className="sp-row">
        <label>
          Readings
          <select
            value={filter}
            onChange={(e) => {
              setFilter(e.target.value)
              go(0)
            }}
          >
            <option value="all">All rows ({pass.rows.length})</option>
            <option value="outside">Outside sweep ({pass.outsideRows})</option>
            <option value="repeated">
              Repeated biases ({pass.repeatedRows})
            </option>
          </select>
        </label>
        {rows.length > size && (
          <div className="sp-row">
            <button
              type="button"
              className="sp-link"
              disabled={!current}
              onClick={() => go(current - 1)}
            >
              Previous rows
            </button>
            <small>
              {first + 1}–{Math.min(first + size, rows.length)} of {rows.length}
            </small>
            <button
              type="button"
              className="sp-link"
              disabled={first + size >= rows.length}
              onClick={() => go(current + 1)}
            >
              Next rows
            </button>
          </div>
        )}
      </div>
      {rows.length ? (
        <StudyTable name="C–V comparison rows">
          <table>
            <thead>
              <tr>
                <th>CSV line</th>
                <th>Gate (V)</th>
                <th>Measured ({unit})</th>
                <th>Simulated ({unit})</th>
                <th>Residual ({unit})</th>
                <th>Match</th>
              </tr>
            </thead>
            <tbody>
              {rows.slice(first, first + size).map((r) => {
                const m = r.estimate
                const notes = [
                  !m
                    ? 'Outside sweep'
                    : m.bracket_V[0] === m.bracket_V[1]
                      ? 'Grid point'
                      : 'Interpolated',
                  r.repeats > 1 ? r.repeats + ' at this bias' : '',
                  m?.caution ? 'Boltzmann caution' : '',
                  r.measured_F_m2 <= 0 ? 'Nonpositive' : '',
                ].filter(Boolean)
                return (
                  <tr key={r.line}>
                    <td>{r.line}</td>
                    <td>{number(r.gateV, 8)}</td>
                    <td>{cap(r.measured_F_m2)}</td>
                    <td>{m ? cap(m.simulated_F_m2) : '—'}</td>
                    <td>
                      {r.residual_F_m2 === null ? '—' : cap(r.residual_F_m2)}
                    </td>
                    <td>{notes.join(' · ')}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </StudyTable>
      ) : (
        <p>No rows in this category.</p>
      )}
    </>
  )
}

function Results({
  result,
  study,
  download,
}: {
  result: Comparison
  study: Study
  download: () => void
}) {
  const [index, select] = useState(0)
  const pass = result.sweeps[index] ?? result.sweeps[0]
  const stats = pass.stats
  return (
    <div className="sp-tools">
      <div className="sp-row">
        <label>
          Measured sweep ({index + 1} of {result.sweeps.length})
          <select value={index} onChange={(e) => select(+e.target.value)}>
            {result.sweeps.map((s, i) => (
              <option key={i} value={i}>
                {i + 1} · {name[s.direction]} · {s.matchedRows}/{s.rows.length}{' '}
                matched
              </option>
            ))}
          </select>
        </label>
        <Export label="Export C–V comparison" action={download} />
      </div>
      <div className="sp-readout">
        <span>Input {range(pass.range_V)}</span>
        <span>Model {range(result.domain_V)}</span>
        {pass.matchedRange_V && <b>Matched {range(pass.matchedRange_V)}</b>}
      </div>
      {pass.outsideRows > 0 && (
        <p className="sp-warning" role="status">
          {pass.outsideRows} of {pass.rows.length} readings fall outside the
          simulated sweep. They remain in the table and export. No extrapolation
          is used.
          {!stats && ' No biases overlap, so error statistics are unavailable.'}
        </p>
      )}
      {pass.nonpositiveRows > 0 && (
        <p className="sp-warning">
          {pass.nonpositiveRows} nonpositive readings. Check the sign convention
          and instrument correction. In-range readings are retained.
        </p>
      )}
      {stats && (
        <>
          <div className="sp-stats">
            <Stat
              label="Distinct biases"
              value={String(stats.distinctBiases)}
              detail={pass.matchedRows + ' matched rows'}
            />
            <Stat
              label="Mean absolute error"
              value={cap(stats.mae_F_m2)}
              detail={unit}
            />
            <Stat
              label="Root mean square error"
              value={cap(stats.rmse_F_m2)}
              detail={unit}
            />
          </div>
          <p>
            Residual = measured minus simulated. Mean residual{' '}
            <b>
              {cap(stats.mean_F_m2)} {unit}
            </b>{' '}
            · largest absolute mean at one bias{' '}
            <b>
              {cap(stats.maxAbs_F_m2)} {unit}
            </b>
            . Each bias gets equal weight after averaging repeats within this
            sweep.
            {stats.distinctBiases === 1 &&
              ' One matched bias cannot describe a curve.'}
          </p>
          <ResidualPlot pass={pass} study={study} />
          {pass.cautionRows > 0 && (
            <small>
              {pass.cautionRows} matched rows touch a simulation point with high
              carrier density. The classical approximation may be unreliable
              there.
            </small>
          )}
        </>
      )}
      <ResidualTable key={index} pass={pass} />
      <small>
        The export includes the input CSV, all sweeps and the simulation. The
        ideal equilibrium model has no hysteresis, interface traps, parasitics
        or frequency response. This comparison does not fit parameters or verify
        the measurement conditions.
      </small>
    </div>
  )
}

type Props = { study: Study; stack: Stack; index: number }
export function TcadComparison({ study, stack, index }: Props) {
  const [csv, edit] = useState('')
  const [filename, setFilename] = useState<string | null>(null)
  const [area, setArea] = useState('')
  const [confirmed, confirm] = useState(false)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const revision = useRef(0)
  const picker = useRef<HTMLInputElement>(null)
  const column = capColumn(csv)
  const total = column?.total
  const parsed = useMemo(() => {
    if (!csv) return null
    try {
      const table = parseCV(csv, area)
      return {
        result: confirmed ? compareCV(table, study.rows, caution) : null,
      }
    } catch (e) {
      return {
        error:
          e instanceof Error ? e.message : 'Check the CSV columns and units.',
      }
    }
  }, [csv, area, confirmed, study.rows])

  function update(text: string) {
    revision.current++
    setLoading(false)
    setFilename(null)
    setError('')
    confirm(false)
    if (picker.current) picker.current.value = ''
    if (!capColumn(text)?.total) setArea('')
    edit(text)
  }
  async function read(file: File) {
    const ticket = ++revision.current
    setError('')
    confirm(false)
    setArea('')
    edit('')
    setFilename(null)
    setLoading(true)
    try {
      if (file.size > maxBytes) throw new Error('Use a CSV of at most 512 KiB.')
      if (!file.size) throw new Error('Choose a nonempty CSV.')
      const text = new TextDecoder('utf-8', { fatal: true }).decode(
        await file.arrayBuffer(),
      )
      if (!text.trim()) throw new Error('Choose a nonempty CSV.')
      if (ticket === revision.current) {
        setFilename(file.name)
        edit(text)
      }
    } catch (e) {
      if (ticket === revision.current)
        setError(
          e instanceof TypeError
            ? 'Choose a UTF-8 CSV.'
            : e instanceof Error
              ? e.message
              : 'Could not open this file.',
        )
    } finally {
      if (ticket === revision.current) setLoading(false)
    }
  }
  function download() {
    if (!confirmed || !parsed?.result) return
    const report = comparisonPacket(csv, filename, area, packet(stack, index))
    save(
      'mos-cv-comparison-300K.json',
      JSON.stringify(report, null, 2),
      'application/json',
    )
  }
  return (
    <section className="sp-panel sp-tools" aria-label="Local C–V comparison">
      <div className="sp-row">
        <h3>Compare measured C–V</h3>
        {(csv || loading || error) && (
          <button className="sp-link" type="button" onClick={() => update('')}>
            Clear measurements
          </button>
        )}
      </div>
      <div>
        <p>
          Choose or paste a quasi-static 300 K sweep in acquisition order.
          Readings stay in this tab. Changes to the ideal stack update the
          comparison locally.
        </p>
        <details style={{ marginTop: 9 }}>
          <summary>CSV columns, units and sweep direction</summary>
          <p>
            Use an unquoted UTF-8 CSV with a header, decimal points and one
            reading per line. The first column is <code>gate_V</code> (V) or{' '}
            <code>gate_mV</code> (mV). Choose one second column below.
          </p>
          <p>
            {capColumns
              .filter((c) => !c.total)
              .map((c) => (
                <span
                  key={c.header}
                  style={{ display: 'inline-block', marginRight: 15 }}
                >
                  <code>{c.header}</code> ({c.label})
                </span>
              ))}
          </p>
          <p>
            For total capacitance, supply active gate area in µm² and use one of
            these columns.
          </p>
          <p>
            {capColumns
              .filter((c) => c.total)
              .map((c) => (
                <span
                  key={c.header}
                  style={{ display: 'inline-block', marginRight: 15 }}
                >
                  <code>{c.header}</code> ({c.label})
                </span>
              ))}
          </p>
          <p>
            Optional third column <code>sweep</code> accepts{' '}
            <code>forward</code> (increasing voltage) or <code>reverse</code>{' '}
            (decreasing). Without labels, a change of direction starts a new
            sweep. A turning point stays in the incoming sweep and repeats start
            the return.
          </p>
          <p>
            Up to 5,000 rows, 128 sweeps and 512 KiB. Linear interpolation uses
            the 25 mV simulated grid.
          </p>
        </details>
      </div>
      <div
        style={{
          display: 'grid',
          gridTemplateColumns:
            'repeat(auto-fit, minmax(min(100%, 240px), 1fr))',
          gap: 16,
          alignItems: 'start',
        }}
      >
        <label>
          Local C–V CSV
          <input
            type="file"
            ref={picker}
            accept=".csv,text/csv"
            onChange={(e) => {
              const f = e.target.files?.[0]
              if (f) void read(f)
            }}
          />
        </label>
        <label>
          Paste C–V CSV
          <textarea
            value={csv}
            rows={3}
            placeholder="gate_V,cap_F_m2"
            spellCheck={false}
            autoComplete="off"
            onPaste={() => setArea('')}
            onChange={(e) => update(e.target.value)}
          />
        </label>
        {total && (
          <label>
            Active gate area (µm²)
            <input
              type="text"
              inputMode="decimal"
              autoComplete="off"
              required
              value={area}
              onChange={(e) => setArea(e.target.value)}
            />
          </label>
        )}
      </div>
      {loading && <small role="status">Reading local file…</small>}
      {column && (
        <small>
          {total
            ? 'Total capacitance in ' +
              column.label +
              ' is divided by active gate area.'
            : 'Input capacitance per area is in ' + column.label + '.'}{' '}
          The plot and table use {unit}.
        </small>
      )}
      {(error || parsed?.error) && (
        <p role="alert" className="sp-warning">
          {error || parsed?.error}
        </p>
      )}
      {csv && (
        <label>
          <input
            type="checkbox"
            checked={confirmed}
            onChange={(e) => confirm(e.target.checked)}
          />
          I confirm this table represents quasi-static C–V at 300 K.
        </label>
      )}
      {parsed?.result && (
        <Results result={parsed.result} study={study} download={download} />
      )}
    </section>
  )
}
