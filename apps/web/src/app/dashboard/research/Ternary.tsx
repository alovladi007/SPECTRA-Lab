import React, { useMemo, useState } from 'react'
import { Export, Reference, Stat, fmt, pct, save } from './common'
import { StudyTable, useStudyWidth } from './StudyViewport'
import { display } from './materialModel'
import {
  decompose,
  energyTolerance,
  fractionTolerance,
  method,
  minima,
  stoichiometry,
  surface,
  type Surface,
  type TernaryAtlas,
  type Triple,
} from './ternaryModel'
import './ternary.css'

type Mixture = ReturnType<typeof decompose>
const percent = (v: number) => (v > 0 && v < 0.00005 ? '<0.01%' : pct(v))
const residual = (v: number) => (v === 0 ? '0' : v.toExponential(1))

function CompositionTriangle({
  hull,
  mix,
  choose,
}: {
  hull: Surface
  mix?: Mixture
  choose: (amounts: Triple) => void
}) {
  const { width, ref } = useStudyWidth(480)
  const left = 24,
    top = 32,
    side = width - 2 * left,
    height = (side * Math.sqrt(3)) / 2
  const X = (x: Triple) => left + side * (x[1] + x[2] / 2)
  const Y = (x: Triple) => top + height * (1 - x[2])
  const xy = (x: Triple) => X(x) + ',' + Y(x)
  const gap = (x: Triple, y: Triple) => Math.hypot(X(x) - X(y), Y(x) - Y(y))
  const vertices = Array.from(hull.vertices, (i) => hull.points[i])
  const [a, b, c] = hull.elements
  function pick(event: React.PointerEvent<SVGSVGElement>) {
    if (!event.isPrimary || event.button !== 0) return
    const matrix = event.currentTarget.getScreenCTM()
    if (!matrix) return
    const { x, y } = new DOMPoint(event.clientX, event.clientY).matrixTransform(
      matrix.inverse(),
    )
    const distance = (p: (typeof vertices)[number]) =>
      Math.hypot(x - X(p.x), y - Y(p.x))
    const nearest = vertices.reduce((u, v) =>
      distance(u) < distance(v) ? u : v,
    )
    if (distance(nearest) <= 8) return choose(nearest.atoms)
    const z = 1 - (y - top) / height
    const r = (x - left) / side - z / 2
    const f = [1 - z - r, r, z]
    if (Math.min(...f) >= -2 / height)
      choose(
        f.map((v) => (v * height < 1 ? 0 : +(v * 100).toFixed(2))) as Triple,
      )
  }
  const label = mix
    ? hull.elements.map((e, i) => e + ' ' + percent(mix.x[i])).join(', ')
    : 'Enter atom amounts to locate the mixture.'
  return (
    <svg
      ref={ref}
      className="sp-chart sp-tern-plot"
      role="img"
      aria-label={
        'Ternary composition. ' +
        a +
        ' at left, ' +
        b +
        ' at right, ' +
        c +
        ' at top. ' +
        label
      }
      viewBox={'0 0 ' + width + ' ' + (height + top + 33)}
      onPointerUp={pick}
    >
      <text x={left} y={top + height + 24} textAnchor="middle">
        {a}
      </text>
      <text x={width - left} y={top + height + 24} textAnchor="middle">
        {b}
      </text>
      <text x={width / 2} y={18} textAnchor="middle">
        {c}
      </text>
      {hull.faces.map(({ a, b, c, indices }) => (
        <polygon
          key={indices.join('-')}
          points={[a, b, c].map(xy).join(' ')}
          fill={
            mix?.phases.length === 3 && mix.indices === indices
              ? '#b8e8dd'
              : '#f0f7f8'
          }
          stroke="#367875"
          strokeWidth="1.1"
        />
      ))}
      {[0.25, 0.5, 0.75].map((v) => (
        <g stroke="#7a99a7" strokeDasharray="3 4" strokeWidth=".8" key={v}>
          <polyline points={[xy([v, 1 - v, 0]), xy([v, 0, 1 - v])].join(' ')} />
          <polyline points={[xy([1 - v, v, 0]), xy([0, v, 1 - v])].join(' ')} />
          <polyline points={[xy([1 - v, 0, v]), xy([0, 1 - v, v])].join(' ')} />
        </g>
      ))}
      {mix && mix.phases.length > 1 && (
        <polygon
          points={mix.phases.map((p) => xy(p.x)).join(' ')}
          fill="none"
          stroke="#00665e"
          strokeWidth="3"
        />
      )}
      {vertices.map((p) => (
        <circle
          key={p.id}
          cx={X(p.x)}
          cy={Y(p.x)}
          r={4.8}
          fill="#00665e"
          stroke="#fff"
        >
          <title>
            {display(p.key)} · {p.id} · {p.formation.toFixed(5)} eV/atom
          </title>
        </circle>
      ))}
      {mix &&
        mix.phases.length > 1 &&
        mix.phases.map((p, i) => {
          // Closely spaced vertices still have exact entries in the table.
          if (
            gap(p.x, mix.x) < 13 ||
            mix.phases.some((q) => p !== q && gap(p.x, q.x) < 17)
          )
            return null
          return (
            <g
              key={p.id}
              pointerEvents="none"
              transform={'translate(' + xy(p.x) + ')'}
            >
              <circle r={8} fill="#00665e" stroke="white" />
              <text className="sp-tern-number" y={4} textAnchor="middle">
                {i + 1}
              </text>
            </g>
          )
        })}
      {mix && (
        <circle
          cx={X(mix.x)}
          cy={Y(mix.x)}
          r={6.5}
          fill="#bc5314"
          stroke="#fff"
          strokeWidth="2"
        >
          <title>{label}</title>
        </circle>
      )}
    </svg>
  )
}

export function Ternary({
  atlas,
  formulas,
  compare,
}: {
  atlas: TernaryAtlas
  formulas: Record<string, string>
  compare: (formula: string) => void
}) {
  const [system, setSystem] = useState('Cu-In-Se')
  const [raw, setRaw] = useState(['25', '30', '45'])
  const data = atlas.systems[system]
  const hull = useMemo(() => surface(system, data), [system, data])
  const rows = useMemo(() => minima(hull), [hull])
  const sorted = [...rows].sort(
    (a, b) => Number(b.vertex) - Number(a.vertex) || a.above - b.above,
  )
  const amounts = raw.map((s) => (s.trim() ? Number(s) : NaN)) as Triple
  const choose = (values: Triple) => setRaw(values.map(String))
  function example(key: string) {
    choose(stoichiometry(key.split('-'), atlas.systems[key].example))
  }
  let mix: Mixture | undefined
  let issue = ''
  try {
    mix = decompose(hull, amounts)
  } catch (error) {
    issue = error instanceof Error ? error.message : 'Check the atom amounts.'
  }
  const target = mix?.x
  const exact =
    target &&
    rows.find((r) =>
      r.x.every((v, i) => Math.abs(v - target[i]) <= fractionTolerance),
    )
  function download() {
    if (!mix) return
    const packet = {
      schema: 'spectra.ternary.decomposition.v1',
      source: atlas.source,
      method,
      system,
      elements: hull.elements,
      units: { energy: 'eV/atom', weight: 'fraction of all atoms' },
      tolerance: {
        atom_fraction: fractionTolerance,
        energy_eV_atom: energyTolerance,
      },
      columns: [...atlas.columns, 'above_envelope_eV_atom'],
      rows: data.rows.map((r, i) => [...r, rows[i].above]),
      facets: data.facets,
      amounts,
      mixture: mix,
    }
    save(
      'SPECTRA-' + system + '-decomposition.json',
      JSON.stringify(packet, null, 2),
      'application/json',
    )
  }
  return (
    <>
      <div className="sp-heading">
        <div>
          <h2>Ternary phase diagrams</h2>
          <p>
            Estimate the lowest-energy mixture at 0 K using Alexandria PBE
            calculations.
          </p>
        </div>
        {mix && <Export label="Export decomposition" action={download} />}
      </div>
      <div className="sp-layout sp-tern-layout">
        <section className="sp-panel">
          <div className="sp-row">
            <h3>Composition triangle</h3>
            <select
              aria-label="Ternary system"
              value={system}
              onChange={(e) => {
                setSystem(e.target.value)
                example(e.target.value)
              }}
            >
              {Object.keys(atlas.systems).map((k) => (
                <option key={k}>{k}</option>
              ))}
            </select>
          </div>
          <div className="sp-stats">
            <Stat
              label="Calculations"
              value={fmt(rows.reduce((s, p) => s + p.n, 0))}
            />
            <Stat label="Compositions" value={fmt(rows.length)} />
            <Stat label="Hull vertices" value={fmt(hull.vertices.size)} />
          </div>
          <CompositionTriangle hull={hull} mix={mix} choose={choose} />
          <p className="sp-note">
            Tap inside the triangle or enter atom amounts. The orange marker
            shows your mixture. Tap a teal dot to select a hull vertex. Dashed
            lines mark 25% increments.
          </p>
        </section>
        <section className="sp-panel sp-tern-result">
          <h3>Relative atom amounts</h3>
          <p>Enter counts or percentages. Values are normalized to 100%.</p>
          <div className="sp-material-fields sp-tern-atoms">
            {hull.elements.map((el, i) => (
              <label key={el}>
                {el}
                <input
                  aria-label={el + ' atom amount'}
                  type="number"
                  min="0"
                  step="any"
                  inputMode="decimal"
                  value={raw[i]}
                  onChange={(e) => {
                    const value = e.target.value
                    setRaw(raw.map((v, j) => (i === j ? value : v)))
                  }}
                />
                <small>{mix ? percent(mix.x[i]) : '—'}</small>
              </label>
            ))}
          </div>
          <div className="sp-row">
            <button
              className="sp-link"
              type="button"
              onClick={() => example(system)}
            >
              Use {data.example}
            </button>
            <button
              className="sp-link"
              type="button"
              onClick={() => choose([1, 1, 1])}
            >
              Equal atoms
            </button>
          </div>
          {issue && (
            <p className="sp-warning" role="alert">
              {issue}
            </p>
          )}
          {mix && (
            <div className="sp-tern-mix" aria-live="polite" aria-atomic="true">
              <h3>Phase fractions by atom</h3>
              {mix.phases.map((p, i) => (
                <div key={p.id} className="sp-tern-phase">
                  <div className="sp-row">
                    <b>
                      {mix.phases.length > 1 && (
                        <span className="sp-tern-index" aria-hidden="true">
                          {i + 1}
                        </span>
                      )}
                      {display(p.key)}
                    </b>
                    <b>{percent(p.weight)}</b>
                  </div>
                  <small>
                    {p.id} · {p.formation.toFixed(5)} eV/atom
                  </small>
                  <div aria-hidden="true">
                    <div style={{ width: p.weight * 100 + '%' }} />
                  </div>
                </div>
              ))}
              <div className="sp-material-energy">
                {mix.energy.toFixed(5)} <small>eV/atom</small>
              </div>
              <small>Mixture formation energy at 0 K</small>
              {exact && (
                <p>
                  Lowest {display(exact.key)} entry lies{' '}
                  {(exact.above * 1000).toFixed(2)} meV/atom above the envelope.
                </p>
              )}
              <p className="sp-note">
                Maximum atom balance error {residual(mix.massError)}. Energy
                bound error {residual(mix.boundError)} eV/atom.
              </p>
            </div>
          )}
        </section>
      </div>
      <section className="sp-panel">
        <h3>Lowest calculated energy at each composition</h3>
        <p className="sp-note">
          Select a composition to inspect its decomposition. Each row represents
          the lowest formation energy among the listed number of calculations.
        </p>
        <StudyTable key={system} name="Ternary formation energies">
          <table>
            <thead>
              <tr>
                <th>Composition</th>
                <th>Above hull · meV/atom</th>
                <th>Hull vertex</th>
                <th>Source ID</th>
                <th>Entries</th>
                <th>eV/atom</th>
                <th>Compare</th>
              </tr>
            </thead>
            <tbody>
              {sorted.map((p) => (
                <tr key={p.id} data-on={p.id === exact?.id}>
                  <td>
                    <button
                      type="button"
                      className="sp-link"
                      onClick={() => choose(p.atoms)}
                    >
                      {display(p.key)}
                    </button>
                  </td>
                  <td>{(p.above * 1000).toFixed(2)}</td>
                  <td>{p.vertex ? 'Yes' : 'No'}</td>
                  <td>{p.id}</td>
                  <td>{p.n}</td>
                  <td>{p.formation.toFixed(5)}</td>
                  <td>
                    {formulas[p.key] && (
                      <button
                        type="button"
                        className="sp-link"
                        onClick={() => compare(formulas[p.key])}
                      >
                        Compare {formulas[p.key]}
                      </button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </StudyTable>
        <details>
          <summary>Method and limits</summary>
          <p>{method}</p>
          <p>
            Every system includes all three pure elements, all binary pairs and
            the ternary entries. Barycentric phase weights reproduce each
            element fraction within 10⁻¹⁰. The energy agrees with the highest
            supporting plane within 10⁻⁹ eV/atom. These numerical tolerances do
            not measure PBE accuracy. Missing structures and changes in
            temperature can change the stable phases. The table uses the
            reconstructed hull. The export also retains Alexandria’s reported
            distances, which can differ.
          </p>
        </details>
        <p className="sp-note">
          <Reference href={'https://doi.org/' + atlas.source.doi}>
            {atlas.source.label} · {atlas.source.authors}
          </Reference>{' '}
          ·{' '}
          <Reference href={atlas.source.license_url}>
            {atlas.source.license}
          </Reference>{' '}
          · {atlas.source.changes}
        </p>
      </section>
    </>
  )
}
