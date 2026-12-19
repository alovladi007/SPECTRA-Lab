import React, { useState } from 'react'
import { Export, fmt, pct, Range, Reference, save, Stat } from './common'

import { Routes, Competition } from './Competition'
import { Refinement, Trajectory } from './Refinement'
import { Validation, Boundary, Electrons } from './Validation'
type Vec = [number, number, number]
interface Structure {
  lattice: [Vec, Vec, Vec]
  species: string[]
  coords: Vec[]
}
interface Proposal {
  parent_gap: number
  formula: string
  sg: number
  parent_formula: string
  parent: string
  floor: number
  scores: number[]
  substitution: [string, string]
  shard: number
  ordinal: number
}
interface Run {
  structure: Structure
  energy_eV: number
  drop_eV: number
  peak_force: number
  peak_stress_GPa: number
  volume_ratio: number
  converged: boolean
  steps: number
}
export interface Relaxation {
  rank: number
  formula: string
  parent: string
  initial: Structure
  nominal: Run
  disturbed: Run
  matched: boolean
  difference_eV: number
  consistent: boolean
}
export interface Proposals {
  generated: number
  missing: number
  missing_compositions: number
  blind: number
  positive: number
  top: number
  hits: number
  shortlist: Proposal[]
}
export type Modes = Record<
  string,
  {
    step: number
    lowest_THz: number
    asymmetry: number
    frequencies_THz: number[]
  }[]
>

function toPoscar(s: Structure, title: string) {
  const groups = Array.from(new Set(s.species))
  return (
    [
      title,
      '1.0',
      ...s.lattice.map((a) => a.join(' ')),
      groups.join(' '),
      groups.map((g) => s.species.filter((v) => v === g).length).join(' '),
      'Direct',
      ...groups.flatMap((g) =>
        s.coords.filter((_, i) => s.species[i] === g).map((v) => v.join(' ')),
      ),
    ].join('\n') + '\n'
  )
}

function Cell({ data }: { data: Structure }) {
  const [pan, turn] = useState(24),
    [elevation, tilt] = useState(-22)
  const a = (pan * Math.PI) / 180,
    b = (elevation * Math.PI) / 180
  const elements = Array.from(new Set(data.species))
  const palette = ['#087a73', '#e59d39', '#625eb4', '#2f87bb', '#a94663']
  const corners = Array.from(
    { length: 8 },
    (_, i) => [i & 1, (i >> 1) & 1, (i >> 2) & 1] as Vec,
  )
  function project(p: Vec) {
    const [x, y, z] = [0, 1, 2].map((k) =>
      p.reduce((s, v, j) => s + (v - 0.5) * data.lattice[j][k], 0),
    )
    const side = x * Math.cos(a) - y * Math.sin(a),
      depth = x * Math.sin(a) + y * Math.cos(a)
    return {
      x: side,
      y: -z * Math.cos(b) + depth * Math.sin(b),
      depth: depth * Math.cos(b) + z * Math.sin(b),
    }
  }
  const box = corners.map(project)
  const radius =
    Math.max(...box.flatMap((c) => [Math.abs(c.x), Math.abs(c.y)])) + 1
  const edges = box.flatMap((p, i) =>
    [1, 2, 4].filter((k) => (i & k) === 0).map((k) => [p, box[i + k]]),
  )
  const dots = data.coords
    .map((p, i) => ({ ...project(p), el: data.species[i] }))
    .sort((c, d) => c.depth - d.depth)
  return (
    <>
      <svg
        viewBox={[-radius, -radius, 2 * radius, 2 * radius].join(' ')}
        className="sp-lattice"
        role="img"
        aria-label="Projected three-dimensional unit cell"
      >
        {edges.map(([c, d], i) => (
          <line
            key={i}
            x1={c.x}
            x2={d.x}
            y1={c.y}
            y2={d.y}
            stroke="#7994a7"
            strokeWidth={0.05}
          />
        ))}
        {dots.map(({ x, y, el, depth }, i) => (
          <g key={i}>
            <circle
              cx={x}
              cy={y}
              r={Math.max(0.29, 0.47 + depth * 0.011)}
              fill={palette[elements.indexOf(el)]}
              stroke="#fff"
              strokeWidth=".05"
            >
              <title>{el}</title>
            </circle>
            <circle
              cx={x - 0.11}
              cy={y - 0.14}
              r=".12"
              fill="#fff"
              opacity={0.45}
            />
          </g>
        ))}
      </svg>
      <div className="sp-row">
        {elements.map((el, i) => (
          <span key={el}>
            <b style={{ color: palette[i] }}>●</b> {el} ×{' '}
            {data.species.filter((x) => x === el).length}
          </span>
        ))}
      </div>
      <div className="sp-fields">
        <Range
          label="Rotate"
          min={-180}
          max={180}
          value={pan}
          change={turn}
          unit="°"
        />
        <Range
          label="Tilt"
          min={-90}
          max={90}
          value={elevation}
          change={tilt}
          unit="°"
        />
      </div>
    </>
  )
}
export function Hypotheses({
  data,
  runs,
  modes,
  boundary,
  electronic,
  trajectory,
  competition,
}: {
  competition: Competition
  trajectory: Trajectory
  data: Proposals
  runs: Relaxation[]
  modes: Modes
  boundary: Boundary
  electronic: Electrons
}) {
  const [rank, choose] = useState(0),
    [trial, set] = useState('nominal')
  const r = runs[rank],
    p = data.shortlist[rank],
    m = modes[r.formula]
  const [step, pick] = useState(trajectory.steps.length - 1)
  const ref = trajectory.formula === r.formula
  const ionic = ref && trial === 'ionic'
  const current = trial === 'disturbed' ? r.disturbed : r.nominal
  const s =
    trial === 'parent'
      ? r.initial
      : ionic
        ? { ...r.nominal.structure, coords: trajectory.steps[step].coords }
        : current.structure
  const parent = trial === 'parent'
  return (
    <>
      <div className="sp-heading">
        <div>
          <h2>Substitution hypotheses</h2>
          <p>
            Inspect proposed crystals and compare two related starting
            geometries.
          </p>
        </div>
        <Export
          label="Export POSCAR"
          action={() =>
            save(
              'POSCAR',
              toPoscar(
                s,
                parent
                  ? r.parent + ' Alexandria PBE'
                  : ionic
                    ? r.formula + ' GPAW Gamma step ' + step
                    : r.formula + ' CHGNet ' + trial + ' hypothesis',
              ),
            )
          }
        />
      </div>
      <div className="sp-layout">
        <section className="sp-panel">
          <div className="sp-row">
            <h3>
              {parent ? p.parent_formula : r.formula} · {s.species.length} atoms
            </h3>
            <div className="sp-segment">
              {[
                'parent',
                'nominal',
                'disturbed',
                ...(ref ? ['ionic'] : []),
              ].map((t, i) => (
                <button
                  key={t}
                  onClick={() => set(t)}
                  aria-pressed={trial === t}
                >
                  {
                    [
                      'Parent',
                      'Direct start',
                      'Perturbed start',
                      'Γ step ' + step,
                    ][i]
                  }
                </button>
              ))}
            </div>
          </div>
          <Cell data={s} />
          {ionic && (
            <Range
              label="Cell step"
              value={step}
              min={0}
              max={trajectory.steps.length - 1}
              change={pick}
              unit=""
            />
          )}
          <p className="sp-note">
            Cell edges and fractional sites projected from the calculated
            lattice. Marker size does not represent atomic radius. The exported
            file uses the selected geometry.
          </p>
        </section>
        <section className="sp-panel sp-tools">
          <h3>Relaxation checks</h3>
          <label>
            Proposed composition
            <select
              value={rank}
              onChange={(e) => {
                choose(+e.target.value)
                set('nominal')
              }}
            >
              {runs.map((v, i) => (
                <option key={v.formula} value={i}>
                  {i + 1}. {v.formula}
                </option>
              ))}
            </select>
          </label>
          <p>
            {p.parent_formula} · {p.parent} · SG {p.sg}
            <br />
            Replace {p.substitution[0]} with {p.substitution[1]} on every
            matching site.
          </p>
          <div className="sp-readout">
            <b>
              {r.consistent
                ? 'Passes both-start checks'
                : 'Further review needed'}
            </b>
          </div>
          <p>
            Final energies differ by {(r.difference_eV * 1000).toFixed(2)}{' '}
            meV/atom.{' '}
            {r.matched
              ? 'The two structures match within tolerance.'
              : 'The two structures did not match within tolerance.'}
          </p>
          {ionic && (
            <p>
              Γ-only calculation at step {step}. See atomic relaxation for the
              force and energy history.
            </p>
          )}
          {!parent && !ionic && (
            <>
              <p>
                {current.converged
                  ? 'Optimizer converged'
                  : 'Step limit reached'}{' '}
                in {current.steps} steps.
                <br />
                Peak force {current.peak_force.toFixed(3)} eV/Å
                <br />
                Peak stress {current.peak_stress_GPa.toFixed(3)} GPa
                <br />
                Volume change {pct(current.volume_ratio - 1, 1)}
              </p>
            </>
          )}
          {m && (
            <p>
              Lowest nontranslational Γ frequency
              <br />
              {m.map((v) => (
                <span key={v.step}>
                  {v.lowest_THz.toFixed(2)} THz at {v.step} Å<br />
                </span>
              ))}
              Negative values flag imaginary modes. See the periodic mesh below.
            </p>
          )}
          <Export
            label="Export calculation"
            action={() =>
              save(
                r.formula + '-hypothesis.json',
                JSON.stringify(
                  {
                    proposal: p,
                    trajectory: ref ? trajectory : undefined,
                    relaxation: r,
                    modes: m,
                    boundary: boundary[r.formula],
                    competition: competition.reactions[r.formula]
                      ? competition
                      : undefined,
                    candidateDFT: electronic[r.formula],
                    parentDFT: electronic[r.parent],
                    source:
                      'Alexandria PBE 2025.07.02, CC BY 4.0. Substituted and relaxed with CHGNet 0.3.0. Research only.',
                  },
                  null,
                  2,
                ),
              )
            }
          />
        </section>
      </div>
      {ref && (
        <Refinement
          data={trajectory}
          step={step}
          change={(i) => {
            pick(i)
            set('ionic')
          }}
        />
      )}
      <Routes name={r.formula} data={competition} />
      <Validation
        name={r.formula}
        parent={r.parent}
        parentGap={p.parent_gap}
        boundary={boundary}
        electronic={electronic}
      />
      <section className="sp-panel">
        <h3>Screening funnel</h3>
        <div className="sp-stats">
          <Stat label="Proposed combinations" value={fmt(data.generated)} />
          <Stat
            label="Absent compositions"
            value={fmt(data.missing_compositions)}
            detail="Across two snapshots"
          />
          <Stat
            label="Two-start checks passed"
            value={
              runs.filter((v) => v.consistent).length + ' / ' + runs.length
            }
          />
        </div>
        <p>
          We substituted one species in training-system parents with a reported
          zero hull, a 0.5–3 eV PBE gap and a direct gap within 50 meV. Scores
          rank the least optimistic of three networks. Each chemical system
          contributes at most one proposal to the shortlist.
        </p>
        <p>
          For {data.blind} proposals with one matching calculation in held-out
          systems, {data.positive} met the two model criteria. Among the top{' '}
          {data.top}, {data.hits} met both. This retrospective check covers only
          known calculations.
        </p>
        <p className="sp-warning">
          Absence from Alexandria and JARVIS does not prove novelty. A
          machine-learned relaxation cannot establish a ground state, a band gap
          or experimental feasibility.
        </p>
        <div className="sp-scroll">
          <table>
            <thead>
              <tr>
                <th>Proposal</th>
                <th>Parent</th>
                <th>Change</th>
                <th>Starting SG</th>
                <th>Minimum score</th>
                <th>Two starts</th>
              </tr>
            </thead>
            <tbody>
              {data.shortlist.map((v, i) => (
                <tr key={i} data-on={i === rank}>
                  <td>
                    {i < runs.length ? (
                      <button
                        className="sp-link"
                        onClick={() => {
                          choose(i)
                          set('nominal')
                        }}
                      >
                        {v.formula}
                      </button>
                    ) : (
                      v.formula
                    )}
                  </td>
                  <td>{v.parent_formula}</td>
                  <td>{v.substitution.join(' → ')}</td>
                  <td>{v.sg}</td>
                  <td>{v.floor.toFixed(4)}</td>
                  <td>
                    {i >= runs.length
                      ? 'Unrun'
                      : runs[i].consistent
                        ? 'Consistent'
                        : 'Review'}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="sp-note">
          Adapted from{' '}
          <Reference href="https://doi.org/10.1088/2515-7639/ae6620">
            Alexandria PBE
          </Reference>{' '}
          ·{' '}
          <Reference href="https://creativecommons.org/licenses/by/4.0/">
            CC BY 4.0
          </Reference>
          . Relaxed with{' '}
          <Reference href="https://doi.org/10.1038/s42256-023-00716-3">
            CHGNet
          </Reference>{' '}
          v0.3.0. The second start expands the lattice 2% and perturbs atoms
          with 0.04 Å Gaussian noise.
        </p>
      </section>
    </>
  )
}
