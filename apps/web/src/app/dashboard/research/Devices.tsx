import React, { useState } from 'react'
import { Export, fmt, pct, Stat, save, Reference } from './common'
type Bench = {
  n: number
  low: number
  on: number
  exceeds_reference: number
  median_on_relative: number[]
  median_low_decades: number[]
}
type Sweep = {
  grid: number[]
  curves: number[][][][]
  summary: Bench
  bias: number
}
type Family = {
  device: string
  dims: [number, number][]
  transfer: Sweep
  output: Sweep
}
interface Check {
  n: number
  exceeds: number
  within_one_percent: number
}
export interface DeviceLibrary {
  simulator: string
  revision: string
  manifest: string
  temperatures: number[]
  gmin: number[]
  families: Family[]
  summary: Bench
  sensitivity: Record<string, Check>
  tolerances: Record<string, number>
}
const names = ['PDK reference', 'GMIN 10⁻¹² S', 'GMIN 10⁻¹⁵ S']
const colors = ['#00776c', '#b56322', '#5457af']
const current = (n: number) => n.toExponential(3) + ' A'
const credit =
  'Adapted from GF180MCU regression data. Copyright 2022 GlobalFoundries PDK Authors. Apache 2.0. SPECTRA extracted I-V sweeps, ran ngspice and calculated deviations.'
function crossing(grid: number[], a: number[], target: number) {
  const i = a.findIndex((v) => v >= target)
  if (i <= 0) return 'Outside range'
  const value =
    grid[i - 1] +
    ((grid[i] - grid[i - 1]) * (target - a[i - 1])) / (a[i] - a[i - 1])
  return value.toFixed(3) + ' V'
}
export function Devices({ data }: { data: DeviceLibrary }) {
  const [family, change] = useState(0),
    [device, select] = useState(0),
    [temp, setTemp] = useState(0)
  const [kind, set] = useState<'transfer' | 'output'>('transfer'),
    [log, toggle] = useState(true),
    [picked, read] = useState(2)
  const f = data.families[family],
    block = f[kind],
    gate = kind === 'transfer',
    p = f.device.startsWith('p'),
    sign = p ? -1 : 1
  const values = block.curves.map((c) => c[temp][device]),
    g = block.grid
  const [w, l] = f.dims[device],
    index = Math.min(picked, g.length - 1)
  const peak = Math.max(...values.flat().map(Math.abs))
  const logMax = Math.ceil(Math.log10(peak)),
    logMin = Math.max(
      -30,
      Math.floor(
        Math.log10(
          Math.min(
            ...values
              .flat()
              .map(Math.abs)
              .filter((v) => v > 0),
          ),
        ),
      ),
    )
  const x = (k: number) => 72 + (500 * k) / (g.length - 1)
  const y = (v: number) =>
    20 +
    244 *
      (1 -
        (log
          ? (Math.log10(Math.max(Math.abs(v), 10 ** logMin)) - logMin) /
            (logMax - logMin)
          : Math.abs(v) / peak))
  const points = (a: number[]) => a.map((v, i) => x(i) + ',' + y(v)).join(' ')
  const shift = Math.abs(values[1][index] - values[2][index]),
    ref = Math.abs(values[0][index])
  const high = shift > ref
  const target = (1e-7 * w) / l
  const stats = data.summary,
    doi =
      'https://github.com/google/globalfoundries-pdk-libs-gf180mcu_fd_pr/tree/' +
      data.revision
  const row = (label: string, v: Check) => (
    <tr key={label}>
      <td>{label}</td>
      <td>{fmt(v.n)}</td>
      <td>{fmt(v.exceeds)}</td>
      <td>{pct(v.exceeds / v.n, 1)}</td>
      <td>{fmt(v.within_one_percent)}</td>
    </tr>
  )
  return (
    <>
      <div className="sp-heading">
        <div>
          <h2>Transistor model verification</h2>
          <p>
            GF180MCU · {fmt(stats.n)} bias points · {data.families.length}{' '}
            device families · {data.simulator}
          </p>
        </div>
        <Export
          label="Export sweep"
          action={() =>
            save(
              f.device + '-' + kind + '.json',
              JSON.stringify(
                {
                  credit,
                  source: doi,
                  manifest: data.manifest,
                  device: f.device,
                  width_um: w,
                  length_um: l,
                  temperature_C: data.temperatures[temp],
                  solver: data.simulator,
                  tolerances: data.tolerances,
                  conductance_S: data.gmin,
                  sweep: kind,
                  columns: [
                    'Vgs',
                    'Vds',
                    'Vbs',
                    'Id_reference_A',
                    'Id_1e-12_A',
                    'Id_1e-15_A',
                  ],
                  rows: g.map((v, i) => [
                    gate ? sign * v : block.bias,
                    gate ? sign * 0.05 : sign * v,
                    0,
                    ...values.map((a) => sign * a[i]),
                  ]),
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
          <div className="sp-row">
            <h3>
              Drain current · |I<sub>D</sub>|
            </h3>
            <div className="sp-segment">
              {[true, false].map((b) => (
                <button
                  key={+b}
                  aria-pressed={log === b}
                  onClick={() => toggle(b)}
                >
                  {b ? 'Log' : 'Linear'}
                </button>
              ))}
            </div>
          </div>
          <div className="sp-legend">
            {names.map((name, i) => (
              <b key={i} style={{ color: colors[i] }}>
                {name}
              </b>
            ))}
          </div>
          <svg
            role="img"
            aria-label="Reference and two calculated drain currents versus bias"
            viewBox="0 0 606 306"
            className="sp-chart"
            onPointerMove={(e) => {
              const rect = e.currentTarget.getBoundingClientRect()
              const t =
                (((e.clientX - rect.left) * 606) / rect.width - 72) / 500
              read(Math.round(Math.min(1, Math.max(0, t)) * (g.length - 1)))
            }}
          >
            {Array.from({ length: 6 }, (_, j) => {
              const v = log
                ? 10 ** Math.round(logMin + ((logMax - logMin) * j) / 5)
                : (peak * j) / 5
              const i = Math.round(((g.length - 1) * j) / 5)
              return (
                <g key={j}>
                  <line x1={72} x2={572} y1={y(v)} y2={y(v)} stroke="#dce5ed" />
                  <text x={65} y={y(v) + 4} textAnchor="end">
                    {v.toExponential(log ? 0 : 1)}
                  </text>
                  <text textAnchor="middle" x={x(i)} y={284}>
                    {(sign * g[i]).toFixed(2)}
                  </text>
                </g>
              )
            })}
            {values.map((a, i) => (
              <polyline
                key={i}
                fill="none"
                stroke={colors[i]}
                strokeWidth={i === 0 ? 3 : 2}
                strokeDasharray={['', '5 4', '2 4'][i]}
                points={points(a)}
              />
            ))}
            <line
              x1={x(index)}
              x2={x(index)}
              y1={14}
              y2={266}
              stroke="#68799a"
              strokeDasharray="3 3"
            />
            {values.map((a, i) => (
              <circle
                key={i}
                cx={x(index)}
                cy={y(a[index])}
                r={4}
                fill={colors[i]}
                stroke="white"
              />
            ))}
          </svg>
          <label className="sp-range">
            <span>
              {gate ? 'Gate' : 'Drain'} voltage
              <b>{(sign * g[index]).toFixed(2)} V</b>
            </span>
            <input
              type="range"
              min={0}
              max={g.length - 1}
              step={1}
              value={index}
              onChange={(e) => read(+e.target.value)}
            />
          </label>
          <div className="sp-scroll">
            <table>
              <thead>
                <tr>
                  <th>Series</th>
                  <th>Current magnitude</th>
                  {gate && <th>V at criterion¹</th>}
                </tr>
              </thead>
              <tbody>
                {values.map((a, i) => (
                  <tr key={i}>
                    <td>{names[i]}</td>
                    <td>{current(Math.abs(a[index]))}</td>
                    {gate && <td>{crossing(g, a, target)}</td>}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className={high ? 'sp-warning' : 'sp-note'}>
            Changing GMIN shifts the result by {current(shift)}.{' '}
            {high
              ? 'This exceeds the reference magnitude. Treat this point as numerically sensitive.'
              : 'This is within the reference magnitude.'}
          </p>
          {gate && (
            <p className="sp-note">
              ¹ First interpolated crossing at 100 nA × W/L ({current(target)}),
              expressed as gate voltage magnitude. The criterion is fixed across
              curves for comparison.
            </p>
          )}
        </section>
        <aside className="sp-panel sp-tools">
          <h3>Device and bias</h3>
          <label>
            Transistor
            <select
              value={family}
              onChange={(e) => {
                change(+e.target.value)
                select(0)
                read(2)
              }}
            >
              {data.families.map((v, i) => (
                <option key={v.device} value={i}>
                  {v.device}
                </option>
              ))}
            </select>
          </label>
          <label>
            Width × length (µm)
            <select value={device} onChange={(e) => select(+e.target.value)}>
              {f.dims.map(([a, b], i) => (
                <option key={i} value={i}>
                  {a} × {b}
                </option>
              ))}
            </select>
          </label>
          <label>
            Temperature
            <select value={temp} onChange={(e) => setTemp(+e.target.value)}>
              {data.temperatures.map((t, i) => (
                <option key={i} value={i}>
                  {t} °C
                </option>
              ))}
            </select>
          </label>
          <label>
            DC sweep
            <select
              value={kind}
              onChange={(e) => {
                const v = e.target.value === 'transfer' ? 'transfer' : 'output'
                set(v)
                toggle(v === 'transfer')
                read(2)
              }}
            >
              <option value="transfer">Transfer · gate voltage</option>
              <option value="output">Output · drain voltage</option>
            </select>
          </label>
          <p>
            Typical corner · V<sub>BS</sub> = 0 V<br />
            {gate
              ? 'VDS = ' + sign * 0.05 + ' V'
              : 'VGS = ' + block.bias + ' V'}
          </p>
          <small>
            {p
              ? 'PMOS · voltage sign restored from the workbook convention. '
              : ''}
            The log view clips zeros at the lower axis bound. The JSON export
            retains signed values.
          </small>
          <p className="sp-note">
            The reference is a published regression table with an HSPICE footer.
            Use it to compare simulators. It is not independent silicon
            validation.
          </p>
        </aside>
      </div>
      <section className="sp-panel">
        <h3>How much does the numerical conductance matter?</h3>
        <p>
          GMIN is the conductance used to aid numerical convergence. Process
          variation and mismatch were disabled. The 10⁻¹² S sweep was repeated
          exactly at every point. The full comparison covers all listed body and
          gate bias steps, including the curves outside the interactive subset.
        </p>
        <div className="sp-stats">
          <Stat label="0 < |I| < 100 pA" value={fmt(stats.low)} />
          <Stat
            label="Shift above reference"
            value={fmt(stats.exceeds_reference)}
          />
          <Stat
            label="Sensitive share"
            value={pct(stats.exceeds_reference / stats.low, 1)}
          />
        </div>
        <div className="sp-scroll">
          <table>
            <thead>
              <tr>
                <th>Reference range</th>
                <th>Points</th>
                <th>Shift &gt; |I|</th>
                <th>Share</th>
                <th>Within 1% of ΔG × VDB</th>
              </tr>
            </thead>
            <tbody>
              {data.temperatures.map((t) =>
                row(
                  'Below 100 pA · ' + t + ' °C',
                  data.sensitivity['small_' + t],
                ),
              )}
              {row(
                'At least 1 µA · all temperatures',
                data.sensitivity.above_microamp,
              )}
            </tbody>
          </table>
        </div>
        <p>
          Across {fmt(stats.on)} points at or above 1 µA, median absolute
          relative errors were{' '}
          {stats.median_on_relative.map((v) => pct(v, 6)).join(' and ')}. Below
          100 pA the median magnitude errors were{' '}
          {stats.median_low_decades.map((v) => v.toFixed(3)).join(' and ')}{' '}
          decades. Values follow the two GMIN settings in legend order.
        </p>
        <p className="sp-note">
          The first-order comparison uses the signed drain-to-body voltage. The
          low-current group omits zero references. Solver tolerances, model
          differences and rounded reference biases also contribute. No universal
          GMIN setting is implied. Recheck convergence for each circuit.
        </p>
        <p className="sp-note">
          {credit} <Reference href={doi}>Source and models</Reference> ·{' '}
          <Reference
            href={
              'https://github.com/google/globalfoundries-pdk-libs-gf180mcu_fd_pr/blob/' +
              data.revision +
              '/LICENSE'
            }
          >
            License
          </Reference>
        </p>
      </section>
    </>
  )
}
