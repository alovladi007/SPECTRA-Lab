import React, { useMemo, useState } from 'react'
import { Export, Reference, Stat, fmt, save } from './common'
import { StudyTable, useStudyWidth } from './StudyViewport'
import { display, envelope, mixture, type Materials } from './materialModel'

const decimals = (x: number) => x.toFixed(4)

export function BinaryDiagram({
  data,
  compare,
}: {
  data: Materials
  compare: (formula: string) => void
}) {
  const [system, setSystem] = useState('Ga-N')
  const [fraction, setFraction] = useState(0.4)
  const [a, b] = system.split('-')
  const { points, hull } = useMemo(
    () => envelope(system, data.systems[system]),
    [system, data],
  )
  const mix = mixture(hull, fraction)
  const plot = useStudyWidth(760)
  const W = plot.width,
    H = 312,
    L = 50,
    R = W - 12,
    T = 20,
    B = H - 48
  const X = (x: number) => L + x * (R - L)
  const lo = Math.min(-0.02, ...points.map((p) => p.y)),
    hi = Math.max(0.02, ...points.map((p) => p.y))
  const Y = (y: number) => B - ((B - T) * (y - lo)) / (hi - lo)
  const exportData = () =>
    save(
      'SPECTRA-' + system + '-hull.json',
      JSON.stringify(
        {
          schema: 'spectra.binary.v1',
          system,
          source: data.sources.pbe,
          convention:
            'Minimum PBE formation energy in eV per atom per reduced composition. Atom fractions. No thermal terms.',
          points,
          hull,
          mixture: mix,
        },
        null,
        2,
      ),
      'application/json',
    )
  return (
    <>
      <div className="sp-heading">
        <div>
          <h2>Binary phase diagrams</h2>
          <p>
            Move along the composition axis to resolve the two phases on the
            lower energy envelope.
          </p>
        </div>
        <Export label="Export phase diagram" action={exportData} />
      </div>
      <div className="sp-layout">
        <section className="sp-panel">
          <div className="sp-stats">
            <Stat
              label="Calculations"
              value={fmt(points.reduce((s, p) => s + p.n, 0))}
            />
            <Stat label="Compositions" value={fmt(points.length)} />
            <Stat label="Hull vertices" value={fmt(hull.length)} />
          </div>
          <div className="sp-row">
            <h3>Formation energy · eV/atom</h3>
            <select
              aria-label="Binary system"
              value={system}
              onChange={(e) => setSystem(e.target.value)}
            >
              {Object.keys(data.systems).map((k) => (
                <option key={k}>{k}</option>
              ))}
            </select>
          </div>
          <svg
            className="sp-chart"
            ref={plot.ref}
            viewBox={'0 0 ' + W + ' ' + H}
            role="img"
            aria-label={system + ' lower convex hull of formation energies'}
          >
            {[0, 1, 2, 3, 4].map((i) => {
              const y = lo + (i * (hi - lo)) / 4
              return (
                <g key={i}>
                  <line x1={L} x2={R} y1={Y(y)} y2={Y(y)} stroke="#dbe4e9" />
                  <text x={L - 6} y={Y(y) + 4} textAnchor="end">
                    {y.toFixed(2)}
                  </text>
                  <text x={X(i / 4)} y={B + 20} textAnchor="middle">
                    {i === 0 ? a : i === 4 ? b : i / 4}
                  </text>
                </g>
              )
            })}
            <text x={(L + R) / 2} y={B + 41} textAnchor="middle">
              {b} atom fraction
            </text>
            <path
              d={hull
                .map((p, i) => (i ? 'L' : 'M') + X(p.x) + ' ' + Y(p.y))
                .join(' ')}
              fill="none"
              stroke="#00756c"
              strokeWidth={2.4}
            />
            {points.map((p) => (
              <circle
                key={p.id}
                cx={X(p.x)}
                cy={Y(p.y)}
                r={hull.includes(p) ? 4.5 : 3.1}
                fill={hull.includes(p) ? '#00756c' : '#8297b1'}
                stroke="white"
              >
                <title>
                  {display(p.key)} · {p.id} · {decimals(p.y)} eV/atom
                </title>
              </circle>
            ))}
            <line
              x1={X(fraction)}
              x2={X(fraction)}
              y1={T}
              y2={B}
              stroke="#a45218"
              strokeDasharray="4 3"
            />
            <circle
              cx={X(fraction)}
              cy={Y(mix.energy)}
              r={5}
              fill="#c35f1b"
              stroke="#fff"
              strokeWidth={1.5}
            />
          </svg>
          <div className="sp-legend">
            <span>Lower envelope</span>
            <span>Composition minima</span>
          </div>
        </section>
        <section className="sp-panel">
          <h3>Phase fractions</h3>
          <label className="sp-range">
            <span>
              {b} atoms <b>{(fraction * 100).toFixed(2)}%</b>
            </span>
            <input
              type="range"
              aria-label={b + ' atom fraction'}
              min={0}
              max={1}
              step={0.001}
              value={fraction}
              onChange={(e) => setFraction(+e.target.value)}
            />
          </label>
          <div className="sp-fraction">
            <div style={{ width: mix.leftFraction * 100 + '%' }} />
          </div>
          {[
            [mix.left, mix.leftFraction],
            [mix.right, mix.rightFraction],
          ].map(([p, weight]) => {
            const point = p as typeof mix.left
            return (
              <div className="sp-readout" key={point.id}>
                <span>{display(point.key)}</span>
                <b>{(Number(weight) * 100).toFixed(2)}%</b>
              </div>
            )
          })}
          <div className="sp-material-energy">
            {decimals(mix.energy)} <small>eV/atom</small>
          </div>
          <p className="sp-note">
            Fractions count atoms. A point on the line represents the minimum
            interpolated formation energy from the indexed phases.
          </p>
          <p className="sp-note">
            This zero-temperature comparison omits entropy, kinetics and
            unobserved phases. Collinear points need no separate vertex.
          </p>
        </section>
      </div>
      <section className="sp-panel">
        <h3>Lowest calculated energy at each composition</h3>
        <p className="sp-note">
          Select a composition to place the marker. Each row names its
          Alexandria calculation. Distances use the binary envelope above.
        </p>
        <StudyTable name="Binary formation energies">
          <table>
            <thead>
              <tr>
                <th>Composition</th>
                <th>Source ID</th>
                <th>Entries</th>
                <th>Fraction {b}</th>
                <th>eV/atom</th>
                <th>Above hull · meV/atom</th>
                <th>Compare</th>
              </tr>
            </thead>
            <tbody>
              {points.map((p) => (
                <tr key={p.id}>
                  <td>
                    <button
                      className="sp-link"
                      onClick={() => setFraction(p.x)}
                    >
                      {display(p.key)}
                    </button>
                  </td>
                  <td>{p.id}</td>
                  <td>{p.n}</td>
                  <td>{decimals(p.x)}</td>
                  <td>{decimals(p.y)}</td>
                  <td>
                    {(
                      1000 * Math.max(0, p.y - mixture(hull, p.x).energy)
                    ).toFixed(2)}
                  </td>
                  <td>
                    {data.formulas[p.key] && (
                      <button
                        className="sp-link"
                        onClick={() => compare(data.formulas[p.key])}
                      >
                        Compare {data.formulas[p.key]}
                      </button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </StudyTable>
        <p className="sp-note">
          <Reference href="https://doi.org/10.1088/2515-7639/ae6620">
            Alexandria PBE · Cavignac et al.
          </Reference>{' '}
          · CC BY 4.0 · Reduced and grouped by SPECTRA.
        </p>
      </section>
    </>
  )
}
