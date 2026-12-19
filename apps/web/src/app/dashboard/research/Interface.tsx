import React, { useMemo, useState } from 'react'
import { apply, build, det, Layer, match, Mat } from './stack'
import { Export, Range, Reference, Stat, pct, save } from './common'

function matrix(m: Mat) {
  return m.map((v) => '[' + v.join(', ') + ']').join(' ')
}
export function Interface({ data }: { data: Layer[] }) {
  const [bot, setBot] = useState('JVASP-664'),
    [film, setFilm] = useState('JVASP-658')
  const [limit, tolerance] = useState(2),
    [cap, bound] = useState(8),
    [spacing, separate] = useState(3.3)
  const [pick, select] = useState(0),
    [u, slide] = useState(0),
    [v, move] = useState(0)
  const bottom = data.find((t) => t.id === bot)!,
    top = data.find((t) => t.id === film)!
  const matches = useMemo(
    () => match(bottom, top, cap, limit / 100),
    [bottom, top, limit, cap],
  )
  const chosen = matches[pick] ?? matches[0]
  const stack = chosen ? build(bottom, top, chosen, spacing, [u, v]) : null
  const cell = chosen?.cell
  const corners = cell
    ? [[0, 0], cell[0], apply([1, 1], cell), cell[1]]
    : [[0, 0]]
  const xs = corners.map((a) => a[0]),
    ys = corners.map((a) => a[1])
  const viewBox = [
    Math.min(...xs) - 1,
    -Math.max(...ys) - 1,
    Math.max(...xs) - Math.min(...xs) + 2,
    Math.max(...ys) - Math.min(...ys) + 2,
  ].join(' ')
  const options = data.map((l) => (
    <option key={l.id} value={l.id}>
      {l.formula} · {l.id}
    </option>
  ))
  return (
    <>
      <div className="sp-heading">
        <div>
          <h2>2D interface builder</h2>
          <p>
            Match two lattice planes and prepare an unrelaxed starting cell.
          </p>
        </div>
        {stack && (
          <Export
            label="Export POSCAR"
            action={() => save('POSCAR', stack.poscar)}
          />
        )}
      </div>
      <div className="sp-layout">
        <section className="sp-panel">
          {stack && chosen ? (
            <>
              <div className="sp-stats">
                <Stat label="Peak strain" value={pct(chosen.peak, 3)} />
                <Stat
                  label="Film rotation"
                  value={chosen.twist.toFixed(2) + '°'}
                />
                <Stat label="Atoms per cell" value={String(chosen.atoms)} />
              </div>
              <div className="sp-legend">
                <span>{bottom.formula} · fixed</span>
                <span>{top.formula} · strained</span>
              </div>
              <svg
                viewBox={viewBox}
                className="sp-lattice"
                role="img"
                aria-label="Supercell projected onto the fixed layer, with sites overlaid"
              >
                <polygon
                  points={corners.map(([x, y]) => x + ',' + -y).join(' ')}
                  stroke="#6b8b9a"
                  strokeWidth=".045"
                  fill="#e2f2f5"
                />
                {stack.sites.map(([el, x, y, z], i) => {
                  const [a, b] = apply([x, y], chosen.cell),
                    bg = i < bottom.sites.length * det(chosen.bottom)
                  return (
                    <circle
                      key={i}
                      cx={a}
                      cy={-b}
                      fill={bg ? '#007f78' : '#616bb0'}
                      stroke="#fff"
                      strokeWidth=".025"
                      opacity={bg ? 0.85 : 0.65}
                      r={bg ? 0.32 : 0.22}
                    >
                      <title>
                        {el} · z {z.toFixed(2)} Å
                      </title>
                    </circle>
                  )
                })}
              </svg>
              <div className="sp-readout">
                <span>{chosen.area.toFixed(2)} Å²</span>
                <span>
                  Film strains{' '}
                  {chosen.strains.map((x) => pct(x, 3)).join(' / ')}
                </span>
              </div>
              <p className="sp-note">
                Top view. Sites can overlap in projection. Rotation is one
                equivalent orientation. The 18 Å vacuum and chosen spacing are
                modeling assumptions. Check registry, bonding and convergence
                before interpreting energies.
              </p>
            </>
          ) : (
            <p role="status">
              No match within these bounds. Increase the strain limit or the
              maximum cell area multiplier.
            </p>
          )}
        </section>
        <section className="sp-panel sp-tools">
          <h3>Layer geometry</h3>
          <label>
            Fixed layer
            <select
              value={bot}
              onChange={(e) => {
                setBot(e.target.value)
                select(0)
              }}
            >
              {options}
            </select>
          </label>
          <label>
            Film
            <select
              value={film}
              onChange={(e) => {
                setFilm(e.target.value)
                select(0)
              }}
            >
              {options}
            </select>
          </label>
          <Range
            label="Maximum area multiplier"
            min={1}
            max={16}
            value={cap}
            change={(q) => {
              bound(q)
              select(0)
            }}
          />
          <Range
            label="Peak strain limit"
            min={0.1}
            max={10}
            step={0.1}
            unit="%"
            value={limit}
            change={(q) => {
              tolerance(q)
              select(0)
            }}
          />
          <Range
            label="Surface separation"
            min={2}
            max={8}
            step={0.1}
            unit="Å"
            value={spacing}
            change={separate}
          />
          <Range
            label="Shift along a"
            min={0}
            max={1}
            step={0.05}
            value={u}
            change={slide}
          />
          <Range
            label="Shift along b"
            min={0}
            max={1}
            step={0.05}
            value={v}
            change={move}
          />
        </section>
      </div>
      <section className="sp-panel">
        <h3>Candidate supercells</h3>
        <p>
          One low-strain match per pair of area multipliers. The search
          enumerates integer sublattices and tests nearby reduced bases. It can
          miss other orientations.
        </p>
        <div className="sp-scroll">
          <table>
            <thead>
              <tr>
                <th>Atoms</th>
                <th>Peak strain</th>
                <th>Rotation</th>
                <th>Fixed transform</th>
                <th>Film transform</th>
              </tr>
            </thead>
            <tbody>
              {matches.map((m, i) => (
                <tr key={i} data-on={chosen === m}>
                  <td>
                    <button className="sp-link" onClick={() => select(i)}>
                      {m.atoms} atoms
                    </button>
                  </td>
                  <td>{pct(m.peak, 3)}</td>
                  <td>{m.twist.toFixed(2)}°</td>
                  <td>{matrix(m.bottom)}</td>
                  <td>{matrix(m.top)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="sp-note">
          {data.length} layer geometries transformed from{' '}
          <Reference href="https://doi.org/10.6084/m9.figshare.6815705.v8">
            JARVIS-DFT 2D
          </Reference>
          . The input filter excludes large cells, tilted vacuum axes and
          insufficient vacuum.
        </p>
      </section>
    </>
  )
}
