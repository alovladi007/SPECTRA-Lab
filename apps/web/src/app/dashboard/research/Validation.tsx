import React from 'react'
import { Reference } from './common'

interface Point {
  q: number[]
  asymmetry: number
  lowest_THz: number
  frequencies_THz: number[]
}
export type Boundary = Record<string, { step: number; grid: Point[] }[]>
interface Electronic {
  params: { spacing: number; mesh: number[]; basis: string; gpaw: string }
  gap_eV: number
  direct_eV: number
  max_force: number
  iterations: number
  valence_k: number[] | null
  conduction_k: number[] | null
  edges_eV: number[][]
  kpoints: number[][]
}
export type Electrons = Record<string, Record<string, Electronic>>
const coord = (k: number[] | null) =>
  k ? '(' + k.map((v) => Number(v.toFixed(3))).join(', ') + ')' : '—'

export function Validation({
  name,
  parent,
  boundary,
  electronic,
  parentGap,
}: {
  name: string
  parent: string
  boundary: Boundary
  electronic: Electrons
  parentGap: number
}) {
  const runs = boundary[name],
    dft = electronic[name]
  if (!runs && !dft) return null
  const negative = runs?.[0]?.grid.filter((_, i) =>
    runs.every((v) => v.grid[i].lowest_THz < 0),
  ).length
  return (
    <>
      {runs && (
        <section className="sp-panel">
          <h3>Vibrations at eight wave vectors · {name}</h3>
          <p>
            Lowest signed frequency from the nominal structure. A minus sign
            denotes an imaginary mode. A small negative value can reflect force
            errors, incomplete relaxation or a physical instability.
          </p>
          <div className="sp-scroll">
            <table>
              <thead>
                <tr>
                  <th>Reduced q</th>
                  {runs.map((r) => (
                    <th key={r.step}>{r.step} Å · THz</th>
                  ))}
                  <th>Sign check</th>
                </tr>
              </thead>
              <tbody>
                {runs[0].grid.map(({ q }, i) => {
                  const points = runs.map((r) => r.grid[i])
                  const count = points.filter((p) => p.lowest_THz < 0).length
                  return (
                    <tr key={i}>
                      <td>{i === 0 ? 'Γ' : coord(q)}</td>
                      {points.map((p, j) => (
                        <td
                          key={j}
                          style={{
                            color: p.lowest_THz < 0 ? '#964d0d' : '#00685f',
                          }}
                        >
                          {p.lowest_THz.toFixed(3)}
                        </td>
                      ))}
                      <td>
                        {count === 0
                          ? 'Positive'
                          : count === points.length
                            ? 'Imaginary at both'
                            : 'Step sensitive'}
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
          <p className={negative ? 'sp-warning' : 'sp-note'}>
            {negative} of 8 points have a negative frequency at both
            displacements. Check with converged first-principles force constants
            before interpreting this screen.
          </p>
          <p className="sp-note">
            2 × 2 × 2 periodic CHGNet force response at fixed cell. Translations
            are removed only at Γ. No long-range polar correction. The
            calculation does not resolve intermediate wave vectors. Download all
            frequencies and symmetry residuals in the calculation export.
          </p>
        </section>
      )}
      {dft && (
        <section className="sp-panel">
          <h3>Independent electronic-structure check · {name}</h3>
          <p>
            Single-point PAW-PBE on the nominal geometry and the original
            parent. The Alexandria parent gap is {parentGap.toFixed(4)} eV.
            Compare the calculated control to that reference before interpreting
            the candidate.
          </p>
          <div className="sp-scroll">
            <table>
              <thead>
                <tr>
                  <th>Geometry</th>
                  <th>k mesh</th>
                  <th>Grid target</th>
                  <th>Gap</th>
                  <th>Direct gap</th>
                  <th>Peak force</th>
                  <th>SCF steps</th>
                </tr>
              </thead>
              <tbody>
                {[name, parent].flatMap((label) =>
                  Object.entries(electronic[label] ?? {}).map(([key, v]) => (
                    <tr key={key + label}>
                      <td>{label}</td>
                      <td>{v.params.mesh.join(' × ')}</td>
                      <td>{v.params.spacing} Å</td>
                      <td>{v.gap_eV.toFixed(3)} eV</td>
                      <td>{v.direct_eV.toFixed(3)} eV</td>
                      <td>{v.max_force.toFixed(3)} eV/Å</td>
                      <td>{v.iterations}</td>
                    </tr>
                  )),
                )}
              </tbody>
            </table>
          </div>
          {Object.entries(dft).map(([key, v]) => (
            <details key={key}>
              <summary>
                {name} · {v.params.mesh.join(' × ')} · valence maximum{' '}
                {coord(v.valence_k)} · conduction minimum{' '}
                {coord(v.conduction_k)}
              </summary>
              <div className="sp-scroll">
                <table>
                  <thead>
                    <tr>
                      <th>Irreducible k</th>
                      <th>Occupied edge (eV)</th>
                      <th>Empty edge (eV)</th>
                      <th>Separation (eV)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {v.kpoints.map((k, j) => (
                      <tr key={j}>
                        <td>{coord(k)}</td>
                        <td>{v.edges_eV[j][3].toFixed(4)}</td>
                        <td>{v.edges_eV[j][4].toFixed(4)}</td>
                        <td>
                          {(v.edges_eV[j][4] - v.edges_eV[j][3]).toFixed(4)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </details>
          ))}
          <p className="sp-warning">
            The largest residual force indicates whether the geometry needs
            further relaxation under PBE. Gaps are sampled Kohn–Sham
            differences, with no spin–orbit coupling or quasiparticle
            correction. These calculations cannot establish a direct transition
            between unsampled points.
          </p>
          <p className="sp-note">
            <Reference href="https://gpaw.readthedocs.io/documentation/lcao/lcao.html">
              GPAW
            </Reference>{' '}
            · localized double-zeta polarized basis · nonmagnetic · Γ-centered
            meshes · 0.05 eV Fermi smearing. Eigenvalues are relative to the
            Fermi level.
          </p>
        </section>
      )}
    </>
  )
}
