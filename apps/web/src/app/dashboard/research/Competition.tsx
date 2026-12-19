import React from 'react'

interface Route {
  fractions: Record<string, number>
  margin_meV: number
  initial_margin_meV: number
  alternate_margin_meV: number
  all_converged: boolean
  dft?: Record<string, number>
}
interface Calculation {
  params: { mesh: number[] }
  effective_spacing: number
  eV_per_atom: number
  max_force?: number
}
export interface Competition {
  reactions: Record<
    string,
    { entries: number; routes: Route[]; largest_meV: number | null }
  >
  phases: Record<
    string,
    {
      formula: string
      sg: number
      sites: number
      relaxed: { peak_force: number; steps: number; energy_eV: number }
    }
  >
  calculations: Record<string, Record<string, Calculation>>
}
const signed = (v?: number) =>
  v === undefined ? '—' : (v >= 0 ? '+' : '') + v.toFixed(2)
export function Routes({ data, name }: { data: Competition; name: string }) {
  const r = data.reactions[name]
  if (!r) return null
  const ids = Array.from(
    new Set(r.routes.flatMap((v) => Object.keys(v.fractions))),
  )
  const paired = r.routes.some((v) => v.dft?.coarse !== undefined)
  const controlled = r.routes.some((v) => v.dft?.adjusted !== undefined)
  const tight = r.routes.some((v) => v.dft?.tight !== undefined)
  const unstableTerm = [name, ...ids].some((k) => {
    const energies = Object.values(data.calculations[k] ?? {}).map(
      (x) => x.eV_per_atom,
    )
    return (
      energies.length > 1 &&
      Math.max(...energies) - Math.min(...energies) > 0.02
    )
  })
  const contrast = r.routes.filter(
    (v) => v.dft?.adjusted !== undefined && v.dft?.coarse !== undefined,
  )
  const badGrid = contrast.some(
    (v) => Math.abs(v.dft!.coarse - v.dft!.adjusted) > 20,
  )
  return (
    <section className="sp-panel">
      <h3>Competing phases · {name}</h3>
      <p>
        From {r.entries.toLocaleString('en-US')} other calculated structures in
        this chemical system and its subsets, we selected the lowest PBE
        formation-energy mixture and alternatives that exclude one component at
        a time. Percentages are fractions of atoms.
      </p>
      <p>
        <b>Candidate energy minus mixture energy · meV/atom.</b> A positive
        value favors the mixture. A negative value only rules against that
        particular mixture under the stated approximation.
      </p>
      <div className="sp-scroll">
        <table>
          <thead>
            <tr>
              <th>Reference mixture</th>
              <th>CHGNet · fixed references</th>
              <th>CHGNet · relaxed</th>
              <th>Second start</th>
              {paired && <th>PAW · coarse</th>}
              {controlled && <th>PAW · ≤0.18 Å</th>}
              {tight && <th>PAW · ≤0.14 Å</th>}
            </tr>
          </thead>
          <tbody>
            {r.routes.map((v, i) => (
              <tr key={i}>
                <td>
                  {Object.entries(v.fractions).map(([id, f]) => (
                    <div key={id}>
                      {(100 * f).toFixed(2)}% {data.phases[id].formula} · {id}
                    </div>
                  ))}
                </td>
                <td>{signed(v.initial_margin_meV)}</td>
                <td>
                  {signed(v.margin_meV)}
                  {!v.all_converged && ' · review'}
                </td>
                <td>{signed(v.alternate_margin_meV)}</td>
                {paired && <td>{signed(v.dft?.coarse)}</td>}
                {controlled && <td>{signed(v.dft?.adjusted)}</td>}
                {tight && <td>{signed(v.dft?.tight)}</td>}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="sp-note">
        Each margin uses a single method on both sides. CHGNet relaxes the
        candidate for both starts. The first column leaves the reference
        geometries as published, then both sides use relaxed geometries. “Second
        start” changes only the candidate. These are selected reaction energies.
        Missing structures could lower the reference further.
      </p>
      {paired && (
        <>
          <p className="sp-warning">
            {unstableTerm &&
              'At least one reference or candidate shifts by more than 20 meV/atom across grids. Treat coarse values as provisional. '}
            {badGrid
              ? 'The energy margin moves by more than 20 meV/atom with the grid. Treat the coarse result as unreliable. '
              : ''}
            PAW-PBE uses the nominal candidate and the original reference
            geometries at fixed positions. Effective grid spacings vary with
            cell shape. The coarser calculation targets 0.22 Å.
            {controlled
              ? ' The finer calculation keeps the same k meshes and limits the cube root of the grid point volume to 0.18 Å.'
              : ''}{' '}
            {tight &&
              'A third grid uses a maximum effective spacing of 0.14 Å. '}
            Dashes indicate an uncomputed comparison or force. Forces above 0.05
            eV/Å require further relaxation.
          </p>
          <details>
            <summary>Check energy references and grid resolution</summary>
            <div className="sp-scroll">
              <table>
                <thead>
                  <tr>
                    <th>Structure</th>
                    <th>k mesh</th>
                    <th>Effective spacing</th>
                    <th>Energy (eV/atom)</th>
                    <th>Peak force (eV/Å)</th>
                  </tr>
                </thead>
                <tbody>
                  {[name, ...ids].flatMap((k) =>
                    Object.entries(data.calculations[k] ?? {}).map(
                      ([level, c]) => (
                        <tr key={k + level}>
                          <td>
                            {k} · {level}
                          </td>
                          <td>{c.params.mesh.join(' × ')}</td>
                          <td>{c.effective_spacing.toFixed(4)} Å</td>
                          <td>{c.eV_per_atom.toFixed(6)}</td>
                          <td>{c.max_force?.toFixed(4) ?? '—'}</td>
                        </tr>
                      ),
                    ),
                  )}
                </tbody>
              </table>
            </div>
          </details>
        </>
      )}
      <details>
        <summary>Inspect the {ids.length} competing phases</summary>
        <div className="sp-scroll">
          <table>
            <thead>
              <tr>
                <th>Source</th>
                <th>Formula</th>
                <th>Input SG</th>
                <th>Sites</th>
                <th>CHGNet steps</th>
                <th>Peak force (eV/Å)</th>
              </tr>
            </thead>
            <tbody>
              {ids.map((k) => {
                const s = data.phases[k]
                return (
                  <tr key={k}>
                    <td>{k}</td>
                    <td>{s.formula}</td>
                    <td>{s.sg}</td>
                    <td>{s.sites}</td>
                    <td>{s.relaxed.steps}</td>
                    <td>{s.relaxed.peak_force.toFixed(4)}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      </details>
    </section>
  )
}
