import React, { useMemo, useState } from 'react'
import { Export, Range, Reference, save, Stat } from './common'
import { measure, spice, Trace, Junctions, readJunction } from './diodeModel'

const mv = (x: number) => (1000 * x).toFixed(2) + ' mV'
const ma = (x: number) => (1000 * x).toPrecision(3) + ' mA'
function Curve({ data }: { data: ReturnType<typeof measure> }) {
  const rows = data.results
  const values = rows.flatMap((r) => [r.volts, r.modeled])
  const min = Math.min(...values),
    max = Math.max(...values)
  const x = (i: number) =>
    65 +
    (542 * Math.log(i / rows[0].amps)) /
      Math.log(rows[rows.length - 1].amps / rows[0].amps)
  const y = (v: number) => 225 - (204 * (v - min)) / (max - min || 1)
  const peak = Math.max(0.0001, ...rows.map((v) => Math.abs(v.residual)))
  return (
    <svg
      role="img"
      aria-label="Measured and fitted forward voltages, then residuals, by log current"
      viewBox="0 0 650 390"
      className="sp-chart"
    >
      {Array.from({ length: 5 }, (_, j) => {
        const v = min + ((max - min) * j) / 4
        const a =
          rows[0].amps * (rows[rows.length - 1].amps / rows[0].amps) ** (j / 4)
        return (
          <g key={j}>
            <path
              d={'M65 ' + y(v) + ' H607 M' + x(a) + ' 21 V225'}
              stroke="#d8e2e8"
              fill="none"
            />
            <text x="54" y={y(v) + 4} textAnchor="end">
              {v.toFixed(3)}
            </text>
            <text x={x(a)} y="359" textAnchor="middle">
              {(a * 1000).toPrecision(3)}
            </text>
          </g>
        )
      })}
      <text x="65" y="13">
        Terminal voltage (V)
      </text>
      <polyline
        stroke="#006e69"
        strokeWidth={2}
        fill="none"
        points={rows.map((r) => x(r.amps) + ',' + y(r.modeled)).join(' ')}
      />
      <text x="65" y="254">
        Measured − model · ±{mv(peak)}
      </text>
      <path d="M65 302 H607" stroke="#8ca1ad" />
      {rows.map((v, i) => (
        <g key={i}>
          <circle cx={x(v.amps)} cy={y(v.volts)} r="2.4" fill="#ba5915">
            <title>
              {ma(v.amps)} · {mv(v.volts)}
            </title>
          </circle>
          <line
            stroke="#5f5aba"
            x1={x(v.amps)}
            x2={x(v.amps)}
            y1={302}
            y2={302 - (36 * v.residual) / peak}
            strokeWidth="2"
          />
        </g>
      ))}
      <text x="335" y="382" textAnchor="middle">
        Measured current (mA) · logarithmic
      </text>
    </svg>
  )
}

export function Junction({ data }: { data: Junctions }) {
  const [local, load] = useState<Trace | null>(null),
    [which, pick] = useState('1n4004_forward')
  const [min, lo] = useState(10),
    [max, hi] = useState(40),
    [temp, setT] = useState(25)
  const [error, warn] = useState(''),
    [log, choose] = useState('1n4004_reverse')
  const trace = which === 'local' && local ? local : data.traces[which]
  const raw = data.traces[log]
  const result = useMemo(() => {
    try {
      return {
        value: measure(trace.points, min * 1e-6, max * 1e-3, temp),
        error: '',
      }
    } catch (e) {
      return { error: e instanceof Error ? e.message : 'Cannot fit curve.' }
    }
  }, [trace, min, max, temp])
  const v = result.value
  const credit =
    which === 'local' ? 'Local terminal data' : data.credit + ' ' + data.source
  return (
    <>
      <div className="sp-heading">
        <div>
          <h2>Junction characterization</h2>
          <p>
            Extract a forward diode model and test how well it predicts withheld
            current ranges.
          </p>
        </div>
        {v && (
          <Export
            label="Export fit"
            action={() =>
              save(
                'diode-fit.json',
                JSON.stringify({ credit, which, trace, fit: v }, null, 2),
              )
            }
          />
        )}
      </div>
      <div className="sp-layout">
        <section className="sp-panel">
          {v ? (
            <>
              <div className="sp-stats">
                <Stat
                  label="Effective ideality"
                  value={v.ideal.toFixed(3)}
                  detail={'At assumed ' + temp + ' °C'}
                />
                <Stat
                  label="Series resistance"
                  value={v.full.series.toPrecision(4) + ' Ω'}
                  detail={'IS ' + v.full.saturation.toExponential(3) + ' A'}
                />
                <Stat
                  label="Withheld RMS"
                  value={mv(v.seriesCV)}
                  detail={'Without Rs  ' + mv(v.plainCV)}
                />
              </div>
              <div className="sp-legend">
                <span>Series model</span>
                <span>Measured</span>
                <span>Residual</span>
              </div>
              <Curve data={v} />
              <p className={v.seriesCV > v.plainCV ? 'sp-warning' : 'sp-note'}>
                Adding series resistance{' '}
                {v.seriesCV > v.plainCV ? 'raises' : 'does not raise'} the
                pooled held-out voltage error. In-sample RMS changes from{' '}
                {mv(v.plain.rms)} to {mv(v.full.rms)}.
              </p>
              {v.edge && (
                <p className="sp-warning">
                  A parameter reached a search bound. Choose a better resolved
                  current window before exporting a model.
                </p>
              )}
            </>
          ) : (
            <p className="sp-warning" role="alert">
              {result.error}
            </p>
          )}
        </section>
        <section className="sp-panel sp-tools">
          <h3>Forward sweep</h3>
          <label>
            Device
            <select
              value={which}
              onChange={(e) => {
                pick(e.target.value)
                warn('')
              }}
            >
              <option value="1n4004_forward">1N4004 · silicon rectifier</option>
              <option value="sb560_forward">SB560 · Schottky</option>
              {local && <option value="local">Local CSV</option>}
            </select>
          </label>
          <Range
            label="Lower current"
            value={min}
            change={lo}
            min={1}
            max={200}
            unit="µA"
          />
          <Range
            label="Upper current"
            value={max}
            change={hi}
            min={1}
            max={100}
            unit="mA"
          />
          <Range
            label="Assumed temperature"
            value={temp}
            change={setT}
            min={-40}
            max={150}
            unit="°C"
          />
          <p>
            {v?.n ?? 0} of {trace.points.length} finite points in the fit.{' '}
            {trace.invalid} invalid readings omitted. Use measured terminal
            voltage. Avoid the compliance plateau near 50 mA on the bundled
            traces.
          </p>
          <label>
            Import forward CSV
            <input
              type="file"
              accept=".csv,text/csv"
              onChange={async (e) => {
                const f = e.target.files?.[0]
                e.target.value = ''
                if (!f) return
                try {
                  if (f.size > 500000) throw Error('Maximum size 500 kB.')
                  load(readJunction(await f.text()))
                  pick('local')
                  warn('')
                } catch (e) {
                  warn(
                    e instanceof Error ? e.message : 'Unable to import trace.',
                  )
                }
              }}
            />
          </label>
          <small>
            Local only · v_meas,i_meas in V and A. An optional leading v_set
            column is accepted. The fit uses positive current and voltage.
          </small>
          {error && (
            <p role="alert" className="sp-warning">
              {error}
            </p>
          )}
          {v && !v.edge && (
            <Export
              label="Export SPICE model"
              action={() =>
                save('SPECTRA_D.lib', '* ' + credit + '\n' + spice(v))
              }
            />
          )}
          <p className="sp-note">
            Forward DC estimate at one assumed temperature. Breakdown,
            capacitance, lifetime and thermal behavior are uncharacterized.
          </p>
        </section>
      </div>
      {v && (
        <section className="sp-panel">
          <h3>Validation across current ranges</h3>
          <p>
            Fit V = n kT/q ln(1 + I/Iₛ) + I Rₛ. Refit four times, holding out
            one consecutive quarter of the current-sorted readings in each run.
            Edge blocks test extrapolation. All four blocks use the same device.
          </p>
          <div className="sp-scroll">
            <table>
              <thead>
                <tr>
                  <th>Withheld current</th>
                  <th>Points</th>
                  <th>RMS · no Rₛ</th>
                  <th>RMS · fitted Rₛ</th>
                  <th>Training Rₛ</th>
                </tr>
              </thead>
              <tbody>
                {v.blocks.map((b, i) => (
                  <tr key={i}>
                    <td>
                      {ma(b.from)} to {ma(b.to)}
                    </td>
                    <td>{b.n}</td>
                    <td>{mv(b.plain.rms)}</td>
                    <td>{mv(b.series.rms)}</td>
                    <td>{b.series.fit.series.toPrecision(4)} Ω</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="sp-note">
            The temperature assumption rescales ideality. The fitted voltage
            slope is {mv(v.full.slope)}. Saturation current is extrapolated and
            can depend strongly on the window. The residuals include instrument
            and lead effects.
          </p>
        </section>
      )}
      <section className="sp-panel">
        <div className="sp-row">
          <h3>Original terminal readings</h3>
          <Export
            label="Export readings"
            action={() =>
              save(
                log + '.csv',
                [
                  'v_set,v_meas,i_meas',
                  ...raw.points.map((x) => x.join(',')),
                ].join('\n'),
                'text/csv',
              )
            }
          />
        </div>
        <label>
          Bench trace
          <select value={log} onChange={(e) => choose(e.target.value)}>
            {Object.keys(data.traces).map((k) => (
              <option key={k}>{k}</option>
            ))}
          </select>
        </label>
        <p>
          Rohde &amp; Schwarz NGU411 · {raw.points.length} finite rows. Compare
          the two reverse sweeps on the 1N4004. The current changes sign between
          ranges at −10 V. The source flags readings below approximately 50 nA
          as unreliable.
        </p>
        <div className="sp-scroll" style={{ maxHeight: 270 }}>
          <table>
            <thead>
              <tr>
                <th>Requested (V)</th>
                <th>Terminal (V)</th>
                <th>Current (A)</th>
                <th>Difference (mV)</th>
              </tr>
            </thead>
            <tbody>
              {raw.points.map(([s, u, i], k) => (
                <tr key={k}>
                  <td>{s}</td>
                  <td>{u.toFixed(6)}</td>
                  <td>{i.toExponential(6)}</td>
                  <td>{((u - s) * 1000).toFixed(3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="sp-note">
          <Reference href={data.source}>
            Spitzlsperger Technologies GmbH · blueberrye.io
          </Reference>{' '}
          ·{' '}
          <Reference href="https://creativecommons.org/licenses/by/4.0/">
            CC BY 4.0
          </Reference>{' '}
          · {data.credit}
        </p>
      </section>
    </>
  )
}
