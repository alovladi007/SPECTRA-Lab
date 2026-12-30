import React, { useMemo, useState } from 'react'
import { Export, Range, Reference, Stat, save } from './common'
import type { Boundary, Electrons } from './Validation'
import { RunPicker, useQuantumImport } from './QuantumImport'
import { MeshTrend, QuantumPlot } from './QuantumPlot'
import { ReferenceStudy, SweepTable } from './QuantumReferences'
import {
  calculate,
  densityCSV,
  edges,
  defaults,
  densityChoice,
  packet,
  pathCSV,
  reopen,
  type Calculation,
  type Parameters,
  type QuantumData,
} from './quantumModel'

export type { QuantumData } from './quantumModel'

const coord = (point: number[]) =>
  '(' + point.map((v) => Number(v.toFixed(4))).join(', ') + ')'
const level = (value: number) =>
  Math.abs(value) < 0.00005 ? '0.0000' : value.toFixed(4)
const magnitude = (value: number | null | undefined) =>
  value == null
    ? '—'
    : value !== 0 && Math.abs(value) < 0.001
      ? value.toExponential(2)
      : value.toFixed(3)
const signed = (value: number | null) =>
  (value !== null && value > 0 ? '+' : '') + magnitude(value)
const sections = [
  'Electronic bands',
  'Lattice vibrations',
  'Convergence',
  'Candidate checks',
  'Reference cells',
]

type StudyProps = {
  data: QuantumData
  settings: Parameters
  result: Calculation
  change: (patch: Partial<Parameters>) => void
}

function SiliconSpectrum({
  data,
  settings,
  result,
  change,
  vibration,
}: StudyProps & { vibration: boolean }) {
  const [point, select] = useState(result.edge.cbm)
  const [zoom, setZoom] = useState(false)
  const active = densityChoice(data, settings.densityMesh)
  const { edge } = result,
    phonon = data.phonons[settings.displacement]
  const rows = vibration ? result.frequencies_THz : result.bands
  const dos = vibration ? result.vibrational : result.electronic
  const { path } = data
  const label = path.ticks.find((t) => t.index === point)?.label
  const split = vibration ? 3 : 4
  const unit = vibration ? 'THz' : 'eV'
  const optical =
    findGamma(phonon.frequencies_THz, data.path.ticks) * result.massScale
  return (
    <>
      <div className="sp-layout">
        <section className="sp-panel">
          {vibration ? (
            <div className="sp-stats">
              <Stat
                label="Γ optical mean"
                value={optical.toFixed(2)}
                detail="THz"
              />
              <Stat
                label="Largest step shift"
                value={result.maxShift_THz.toFixed(3)}
                detail="THz · path"
              />
              <Stat
                label="Lattice Cᵥ"
                value={result.heat_J_molK?.toFixed(2) ?? '—'}
                detail="J mol⁻¹ K⁻¹"
              />
            </div>
          ) : (
            <div className="sp-stats">
              <Stat
                label="Path gap"
                value={edge.gap_eV.toFixed(4)}
                detail={
                  edge.direct_eV - edge.gap_eV > 1e-6
                    ? 'eV · indirect'
                    : 'eV · direct'
                }
              />
              <Stat
                label="Direct on path"
                value={edge.direct_eV.toFixed(4)}
                detail="eV · minimum"
              />
              <Stat
                label="DOS mesh gap"
                value={result.meshEdge.gap_eV.toFixed(4)}
                detail={'eV · ' + active.dos.mesh + '³ points'}
              />
            </div>
          )}
          <div className="sp-row">
            <h3>{vibration ? 'Phonon dispersion' : 'Band dispersion'}</h3>
            {!vibration && (
              <label>
                <input
                  type="checkbox"
                  checked={zoom}
                  onChange={(e) => setZoom(e.target.checked)}
                />
                Zoom to band edges
              </label>
            )}
          </div>
          <div
            className="sp-row"
            style={{ justifyContent: 'flex-start', marginTop: 7 }}
          >
            <small style={{ color: '#00756c' }}>
              ● {vibration ? 'Lowest three modes' : 'Occupied'}
            </small>
            <small style={{ color: '#304f91' }}>
              ● {vibration ? 'Upper three modes' : 'Empty'}
            </small>
            {!vibration && <small>Shading marks the path gap.</small>}
          </div>
          <QuantumPlot
            path={path}
            rows={rows}
            density={dos}
            point={point}
            select={select}
            vibration={vibration}
            zoom={!vibration && zoom}
            gap={edge.gap_eV}
          />
          <div className="sp-readout">
            <b>
              {label ?? (vibration ? 'q' : 'k')} {coord(path.fractional[point])}
            </b>
            <span>
              {path.distance_invA[point].toFixed(4)} Å⁻¹ along the path
            </span>
            <span>
              {vibration
                ? 'Step shift ' +
                  result.sensitivity_THz[point].toFixed(4) +
                  ' THz'
                : 'Local gap ' +
                  (rows[point][4] - rows[point][3]).toFixed(4) +
                  ' eV'}
            </span>
          </div>
          <div className="sp-fields">
            <Range
              label={vibration ? 'Wave vector q' : 'Wave vector k'}
              min={1}
              max={rows.length}
              value={point + 1}
              unit={'of ' + rows.length}
              change={(i) => select(i - 1)}
            />
          </div>
          <div
            className="sp-segment"
            role="group"
            aria-label="Select a symmetry point"
          >
            {path.ticks.map((t) => (
              <button
                key={t.index}
                aria-pressed={t.index === point}
                onClick={() => select(t.index)}
                aria-label={t.label + ' at point ' + (t.index + 1)}
              >
                {t.label}
              </button>
            ))}
            {!vibration && (
              <button
                aria-pressed={edge.cbm === point}
                onClick={() => select(edge.cbm)}
              >
                Conduction minimum
              </button>
            )}
          </div>
          <p className="sp-note">
            Select a point on the plot or move the slider. Coordinates are
            fractions of the primitive reciprocal vectors.
            {vibration
              ? ' Frequencies are ordered at each point. Small Γ translation residuals round to zero. Negative mode values denote imaginary frequencies.'
              : ' The four occupied and four empty levels use the path valence maximum as zero.'}
          </p>
        </section>
        <aside className="sp-panel sp-tools">
          <h3>{vibration ? 'Isotope and temperature' : 'Density of states'}</h3>
          {vibration ? (
            <React.Fragment>
              <label>
                Displacement pair
                <select
                  value={settings.displacement}
                  onChange={(e) => change({ displacement: +e.target.value })}
                >
                  {data.phonons.map((row, i) => (
                    <option key={i} value={i}>
                      ±{row.step_A} Å
                    </option>
                  ))}
                </select>
              </label>
              <Range
                label="Uniform atomic mass"
                unit="u"
                min={27}
                max={31}
                step={0.001}
                value={settings.mass_u}
                change={(mass_u) => change({ mass_u })}
              />
              <Range
                label="Temperature"
                unit="K"
                min={5}
                max={1200}
                step={5}
                value={settings.temperature}
                change={(temperature) => change({ temperature })}
              />
              <Range
                label="Phonon broadening σ"
                unit="THz"
                min={0.05}
                max={0.6}
                step={0.01}
                value={settings.sigmaTHz}
                change={(sigmaTHz) => change({ sigmaTHz })}
              />
              <small>
                Mass scales every mode by {result.massScale.toFixed(5)}.
                Temperature affects the harmonic heat capacity only.
              </small>
            </React.Fragment>
          ) : (
            <>
              {data.refinement && (
                <label>
                  Self-consistent density
                  <select
                    value={active.source.mesh}
                    onChange={(e) => change({ densityMesh: +e.target.value })}
                  >
                    <option value={8}>8³ · original</option>
                    {data.refinement.paths.map(({ mesh }) => (
                      <option value={mesh} key={mesh}>
                        {mesh}³ · {active.source.cutoff_eV} eV
                      </option>
                    ))}
                  </select>
                </label>
              )}
              <Range
                label="Electronic broadening σ"
                unit="meV"
                min={40}
                max={400}
                step={10}
                value={settings.sigmaMeV}
                change={(sigmaMeV) => change({ sigmaMeV })}
              />
              <p>
                The DOS weights {active.dos.k.length} irreducible k points on a{' '}
                {active.dos.mesh}³ mesh. Each band contributes two spin states
                per primitive cell.
              </p>
              <small>
                Broadening changes the plot only. Gaussian tails can extend into
                the gap.
              </small>
            </>
          )}
          <div className="sp-readout">
            <span>Integrated DOS</span>
            <b>
              {dos.integral.toFixed(3)} {vibration ? 'modes' : 'states'} / cell
            </b>
          </div>
          <div>
            <h3>
              {vibration ? 'Mode frequencies' : 'Band energies'} · {unit}
            </h3>
            <table aria-label="Values at selected wave vector">
              <thead>
                <tr>
                  <th>Rank</th>
                  <th>{vibration ? 'Lower' : 'Occupied'}</th>
                  <th>{vibration ? 'Upper' : 'Empty'}</th>
                </tr>
              </thead>
              <tbody>
                {rows[point].slice(0, split).map((value, i) => (
                  <tr key={i}>
                    <td>
                      {i + 1} / {i + 1 + split}
                    </td>
                    <td>{level(value)}</td>
                    <td>{level(rows[point][i + split])}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <button
            className="sp-link"
            onClick={() => {
              const reset = defaults(data)
              change(reset)
              select(edges(densityChoice(data, reset.densityMesh).bands.eV).cbm)
              setZoom(false)
            }}
          >
            Restore silicon defaults
          </button>
        </aside>
      </div>
      {vibration ? (
        <PhononReview data={data} result={result} settings={settings} />
      ) : (
        <ValleyReview data={data} result={result} />
      )}
    </>
  )
}

function findGamma(rows: number[][], ticks: QuantumData['path']['ticks']) {
  const gamma = ticks.find((t) => t.label === 'Γ')!
  return rows[gamma.index].slice(3).reduce((s, v) => s + v, 0) / 3
}

function ValleyReview({ data, result }: Pick<StudyProps, 'data' | 'result'>) {
  const { source } = data,
    { edge } = result
  return (
    <section className="sp-panel">
      <h3>Conduction valley along Γ–X</h3>
      <p>
        Fit a quadratic around the lowest sampled conduction energy on Γ–X. A
        wider window tests how much the inferred longitudinal electron mass
        depends on local curvature.
      </p>
      <div className="sp-scroll">
        <table aria-label="Longitudinal mass sensitivity">
          <thead>
            <tr>
              <th>Fit points</th>
              <th>Half-width · Å⁻¹</th>
              <th>Fraction Γ–X</th>
              <th>m* / mₑ</th>
              <th>RMS · meV</th>
            </tr>
          </thead>
          <tbody>
            {result.valley.map((row, i) =>
              row ? (
                <tr key={i}>
                  <td>{row.points}</td>
                  <td>{row.halfWidth_invA.toFixed(4)}</td>
                  <td>{row.fraction.toFixed(4)}</td>
                  <td>{row.longitudinal_me.toFixed(4)}</td>
                  <td>
                    {row.points === 3 ? 'Exact fit' : row.rms_meV.toFixed(3)}
                  </td>
                </tr>
              ) : (
                <tr key={i}>
                  <td>{2 * i + 3}</td>
                  <td colSpan={4}>Insufficient samples around this minimum</td>
                </tr>
              ),
            )}
          </tbody>
        </table>
      </div>
      <p>
        Alexandria reports {source.gap_eV.toFixed(4)} eV for the fundamental gap
        and {source.direct_eV.toFixed(4)} eV for the direct gap. The
        corresponding path differences are{' '}
        {signed(1000 * (edge.gap_eV - source.gap_eV))} and{' '}
        {signed(1000 * (edge.direct_eV - source.direct_eV))} meV.
      </p>
      <p className="sp-warning">
        Both studies use PBE. Agreement tests numerical consistency, and cannot
        establish an experimental gap. Extrema can lie between samples or
        outside this path. A single valley curvature does not determine
        mobility.
      </p>
    </section>
  )
}

function PhononReview({ data, result, settings }: Omit<StudyProps, 'change'>) {
  const p = data.phonons[settings.displacement]
  const profile = data.refinement?.thermal[settings.displacement]
  return (
    <section className="sp-panel">
      <h3>Finite-displacement check</h3>
      <p>
        GPAW forces from opposite displacements of one silicon site supply the
        harmonic force constants. Phonopy expands them by symmetry, then
        enforces translation and permutation symmetry.
      </p>
      <div className="sp-scroll">
        <table aria-label="Phonon displacement comparison">
          <thead>
            <tr>
              <th>Pair</th>
              <th>SCF steps ±</th>
              <th>Max net force · eV/Å</th>
              <th>Γ optical · THz</th>
              <th>Path minimum · THz</th>
            </tr>
          </thead>
          <tbody>
            {data.phonons.map((row, i) => (
              <tr key={i} data-on={settings.displacement === i}>
                <td>±{row.step_A} Å</td>
                <td>{row.runs.map((r) => r.iterations).join(' / ')}</td>
                <td>
                  {Math.max(
                    ...row.runs.map((r) => r.net_force_eV_A),
                  ).toExponential(2)}
                </td>
                <td>
                  {(
                    findGamma(row.frequencies_THz, data.path.ticks) *
                    result.massScale
                  ).toFixed(4)}
                </td>
                <td>
                  {level(
                    Math.min(...row.frequencies_THz.map((r) => r[0])) *
                      result.massScale,
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p>
        The {p.dos.mesh}³ shifted q mesh contains {p.dos.q.length} weighted
        representatives. Its lowest signed frequency is{' '}
        {result.minimumMesh_THz.toFixed(4)} THz.
        {result.heat_J_molK === null
          ? ' Heat capacity is withheld because this mesh contains an imaginary mode.'
          : ' The harmonic heat capacity sums six unbroadened modes and divides by two atoms per primitive cell.'}
      </p>
      {profile && (
        <>
          <h3 style={{ marginTop: 20 }}>Heat capacity and q-point sampling</h3>
          <p>
            These benchmarks use the selected ±{p.step_A} Å force pair at the
            original mass of {p.mass_u} u. The highlighted row shows the mesh
            used by the interactive calculation. Changing the q mesh tests
            numerical integration with the same finite supercell.
          </p>
          <div className="sp-scroll">
            <table aria-label="Harmonic heat capacity sampling">
              <thead>
                <tr>
                  <th>q mesh</th>
                  <th>Reduced q</th>
                  <th>Min · THz</th>
                  {profile.temperature_K.map((t) => (
                    <th key={t}>{t} K</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {profile.runs.map((row) => (
                  <tr key={row.mesh} data-on={row.mesh === p.dos.mesh}>
                    <td>{row.mesh}³</td>
                    <td>{row.points.toLocaleString('en-US')}</td>
                    <td>{row.minimum_THz.toFixed(4)}</td>
                    {row.heat_J_molK.map((value, index) => (
                      <td key={index}>
                        {value?.toFixed(
                          profile.temperature_K[index] < 10 ? 6 : 4,
                        ) ?? '—'}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <small>
            Columns by temperature give Cᵥ in J mol⁻¹ K⁻¹ per mole of atoms. At
            low temperatures, heat capacity is especially sensitive to how
            closely the mesh approaches Γ.
          </small>
        </>
      )}
      <h3 style={{ marginTop: 20 }}>Acoustic slopes near Γ</h3>
      <p>
        Each speed estimates the slope of angular frequency against wave number
        using three nearby samples and the acoustic origin. The last column
        gives the largest shift when only the closest sample is used.
      </p>
      <div className="sp-scroll">
        <table aria-label="Acoustic velocity estimates">
          <thead>
            <tr>
              <th>Direction</th>
              <th>Mode 1 · km/s</th>
              <th>Mode 2 · km/s</th>
              <th>Mode 3 · km/s</th>
              <th>Max shift · km/s</th>
            </tr>
          </thead>
          <tbody>
            {result.acoustic.map((row) => (
              <tr key={row.direction}>
                <td>{row.direction}</td>
                {row.speeds_km_s.map((v, i) => (
                  <td key={i}>{v.toFixed(3)}</td>
                ))}
                <td>{row.maxChange_km_s.toFixed(3)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="sp-warning">
        The {p.supercell.join(' × ')} supercell limits the interaction range.
        Intermediate q points use Fourier interpolation. Step sensitivity
        compares sorted frequencies at each point. It cannot establish
        convergence with supercell size or identify a mode through a crossing.
      </p>
    </section>
  )
}

function ConvergenceReview({ data, result, settings, change }: StudyProps) {
  const current = result.convergence[result.convergence.length - 1]
  const active = densityChoice(data, settings.densityMesh)
  const fields =
    active.source === active.dos
      ? ([
          ['SCF and DOS mesh', active.dos],
          ['Path', active.bands],
        ] as const)
      : ([
          ['SCF mesh', active.source],
          ['DOS mesh', active.dos],
          ['Path', active.bands],
        ] as const)
  const finalCutoff = result.refinement?.cutoffs.at(-1)
  const fixed = result.refinement?.paired.at(-1)
  const successive = result.convergence.reduce(
    (count, row) => (row.changed === 'k mesh' && row.within ? count + 1 : 0),
    0,
  )
  return (
    <section className="sp-panel">
      <h3>Isolation of cutoff and k-mesh effects</h3>
      <p>
        Each row is a self-consistent calculation on the same two-atom cell.
        Compare adjacent runs as the cutoff increases, then the k mesh. A row
        meets the chosen tolerance only when both absolute changes pass.
      </p>
      <div className="sp-fields">
        <Range
          label="Energy and gap tolerance"
          min={1}
          max={50}
          value={settings.toleranceMeV}
          unit="meV/atom and meV"
          change={(toleranceMeV) => change({ toleranceMeV })}
        />
        <div className="sp-readout" role="status">
          <span>Last mesh step</span>
          <b>{current.within ? 'Within tolerance' : 'Outside tolerance'}</b>
          {result.refinement && (
            <span>Consecutive passes at the end · {successive}</span>
          )}
        </div>
      </div>
      {result.refinement && (
        <MeshTrend
          rows={result.convergence}
          tolerance={settings.toleranceMeV}
        />
      )}
      <SweepTable
        rows={result.convergence}
        label="Silicon convergence series"
      />
      <p className="sp-warning">
        A denser sampling grid can move the conduction edge even when total
        energy changes very little. Energy shifts below 0.004 meV/atom are
        smaller than the SCF energy stopping criterion. The test compares
        consecutive settings. It cannot establish the infinite-basis,
        continuous-zone limit.
      </p>
      {result.refinement && finalCutoff && fixed && (
        <>
          <h3 style={{ marginTop: 20 }}>
            Cutoff check on the {finalCutoff.mesh}³ mesh
          </h3>
          <p>
            At fixed sampling, raising the plane-wave cutoff tests basis
            sensitivity. The final step is{' '}
            <b>{finalCutoff.within ? 'within' : 'outside'} tolerance</b> for
            this mesh.
          </p>
          <SweepTable
            rows={result.refinement.cutoffs}
            label="Silicon cutoff comparison"
          />
          <h3 style={{ marginTop: 20 }}>Matched band paths</h3>
          <p>
            Each density supplies the same {data.path.fractional.length} k
            points. Align the valence maxima, then compare all eight sorted
            energies at each point to the previous row. The last change has a
            maximum shift of {magnitude(fixed.maxShift_meV)} meV. Select a
            density to inspect its spectrum in Electronic bands.
          </p>
          <div className="sp-scroll">
            <table aria-label="Silicon matched paths">
              <thead>
                <tr>
                  <th>SCF density</th>
                  <th>Gap · eV</th>
                  <th>Minimum direct · eV</th>
                  <th>Δgap · meV</th>
                  <th>RMS · meV</th>
                  <th>Max |shift| · meV</th>
                </tr>
              </thead>
              <tbody>
                {result.refinement.paired.map((row) => (
                  <tr key={row.mesh} data-on={active.source.mesh === row.mesh}>
                    <td>
                      <button
                        className="sp-link"
                        aria-pressed={active.source.mesh === row.mesh}
                        onClick={() => change({ densityMesh: row.mesh })}
                      >
                        {row.mesh}³
                      </button>
                    </td>
                    <td>{row.gap_eV.toFixed(6)}</td>
                    <td>{row.direct_eV.toFixed(6)}</td>
                    <td>{signed(row.delta_gap_meV)}</td>
                    <td>{magnitude(row.rmsShift_meV)}</td>
                    <td>{magnitude(row.maxShift_meV)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <h3 style={{ marginTop: 20 }}>Resolving the Γ–X minimum</h3>
          <p>
            A separate sweep at the {data.refinement?.valley.mesh}³ density
            divides each Γ–X interval into eight. Each row keeps a progressively
            finer subset of the same eigenvalues. Narrower fits can expose both
            curvature and numerical noise.
          </p>
          <div className="sp-scroll">
            <table aria-label="Gamma to X resolution">
              <thead>
                <tr>
                  <th>Samples</th>
                  <th>Spacing · Å⁻¹</th>
                  <th>Gap · eV</th>
                  <th>m* / mₑ · 3 points</th>
                  <th>5 points</th>
                  <th>7 points</th>
                  <th>Fraction Γ–X · 5 points</th>
                </tr>
              </thead>
              <tbody>
                {result.refinement.valley.map((row) => (
                  <tr key={row.samples}>
                    <td>{row.samples}</td>
                    <td>{row.step_invA.toFixed(5)}</td>
                    <td>{row.edge.gap_eV.toFixed(6)}</td>
                    {row.fits.map((fit, i) => (
                      <td key={i}>{fit?.longitudinal_me.toFixed(5) ?? '—'}</td>
                    ))}
                    <td>{row.fits[1]?.fraction.toFixed(5) ?? '—'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
      <h3 style={{ marginTop: 20 }}>Same density, different sampling</h3>
      <p>
        The selected {active.source.mesh}³ solution at {active.source.cutoff_eV}{' '}
        eV supplies the density for both the band path and the {active.dos.mesh}
        ³ DOS mesh. Sampling different points can move the estimated minimum
        gap.
      </p>
      <div className="sp-scroll">
        <table aria-label="Band edge sampling">
          <thead>
            <tr>
              <th>Set</th>
              <th>Gap · eV</th>
              <th>Minimum direct · eV</th>
              <th>Valence maximum</th>
              <th>Conduction minimum</th>
            </tr>
          </thead>
          <tbody>
            {fields.map(([label, set], i) => {
              const row = edges(set.eV)
              return (
                <tr key={i}>
                  <td>{label}</td>
                  <td>{row.gap_eV.toFixed(4)}</td>
                  <td>{row.direct_eV.toFixed(4)}</td>
                  <td>{coord(set.k[row.vbm])}</td>
                  <td>{coord(set.k[row.cbm])}</td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </section>
  )
}

function CandidateChecks({
  electronic,
  boundary,
  open,
}: {
  electronic: Electrons
  boundary: Boundary
  open?: (id: string) => void
}) {
  const [name, pick] = useState(Object.keys(boundary)[0])
  const [threshold, limit] = useState(0.1)
  const tests = boundary[name]
  const points = tests[0].grid.map(({ q }, i) => {
    const matched = tests.map((t) => t.grid[i])
    const minima = matched.map((p) => p.lowest_THz)
    const counts = matched.map(
      (p) => p.frequencies_THz.filter((v) => v < -threshold).length,
    )
    return {
      q,
      minima,
      counts,
      persistent: minima.every((f) => f < -threshold),
    }
  })
  return (
    <>
      <section className="sp-panel">
        <h3>GPAW edge audit</h3>
        <p>
          Recompute gaps from the four occupied and four empty levels stored for
          each irreducible k point in the Hypotheses study. The residual
          compares the reconstructed gap with the original GPAW report.
        </p>
        <div className="sp-scroll">
          <table aria-label="GPAW archive checks">
            <thead>
              <tr>
                <th>Cell</th>
                <th>k mesh</th>
                <th>Grid · Å</th>
                <th>Gap · eV</th>
                <th>Direct · eV</th>
                <th>Residual · μeV</th>
                <th>Max force · eV/Å</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(electronic).flatMap(([label, runs]) =>
                Object.entries(runs).map(([level, row]) => {
                  const edge = edges(row.edges_eV)
                  return (
                    <tr data-on={name === label} key={label + level}>
                      <td>
                        {open ? (
                          <button
                            className="sp-link"
                            onClick={() => open(label)}
                          >
                            {label}
                          </button>
                        ) : (
                          label
                        )}
                      </td>
                      <td>{row.params.mesh.join(' × ')}</td>
                      <td>{row.params.spacing}</td>
                      <td>{edge.gap_eV.toFixed(5)}</td>
                      <td>{edge.direct_eV.toFixed(5)}</td>
                      <td>{signed(1e6 * (edge.gap_eV - row.gap_eV))}</td>
                      <td>{row.max_force.toFixed(4)}</td>
                    </tr>
                  )
                }),
              )}
            </tbody>
          </table>
        </div>
        <p className="sp-note">
          These nonmagnetic PAW-PBE calculations use localized orbitals. Changes
          in mesh and grid spacing are coupled. The stored edge precision limits
          the residual check.
        </p>
      </section>
      <section className="sp-panel">
        <h3>Imaginary modes in CHGNet force responses</h3>
        <div className="sp-fields">
          <label>
            Candidate cell
            <select value={name} onChange={(e) => pick(e.target.value)}>
              {Object.keys(boundary).map((label) => (
                <option key={label}>{label}</option>
              ))}
            </select>
          </label>
          <Range
            label="Imaginary frequency threshold"
            unit="THz"
            min={0}
            max={1}
            step={0.05}
            value={threshold}
            change={limit}
          />
        </div>
        <div className="sp-row">
          <p role="status">
            <strong>
              {points.filter((p) => p.persistent).length} of {points.length} q
              points
            </strong>{' '}
            have modes below −{threshold.toFixed(2)} THz at both displacements.
          </p>
          {open && (
            <button className="sp-link" onClick={() => open(name)}>
              View candidate structure
            </button>
          )}
          <Export
            label="Export candidate check"
            action={() =>
              save(
                'spectra-candidate-check.json',
                JSON.stringify({
                  schema: 'spectra-candidate-check-1',
                  name,
                  threshold_THz: threshold,
                  points,
                  boundary: tests,
                  electronic,
                  methods: {
                    boundary: 'CHGNet 0.3.0 force response, 2x2x2',
                    electronic: 'GPAW PAW-PBE LCAO',
                  },
                }),
                'application/json',
              )
            }
          />
        </div>
        <div className="sp-scroll">
          <table aria-label="Imaginary mode count by displacement">
            <thead>
              <tr>
                <th>Reduced q</th>
                {tests.map((t) => (
                  <th key={t.step}>{t.step} Å · min THz</th>
                ))}
                <th>Modes below threshold</th>
                <th>Both steps</th>
              </tr>
            </thead>
            <tbody>
              {points.map((p, i) => (
                <tr key={i}>
                  <td>{coord(p.q)}</td>
                  {p.minima.map((frequency, j) => (
                    <td key={j}>{frequency.toFixed(4)}</td>
                  ))}
                  <td>{p.counts.join(' / ')}</td>
                  <td>{p.persistent ? 'Yes' : 'No'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="sp-warning">
          These eight wave vectors are a learned force-model screen. The two
          displacement checks share a geometry and model. Confirm persistent
          imaginary modes with relaxed first-principles calculations.
        </p>
      </section>
    </>
  )
}

export function Quantum({
  data,
  electronic,
  boundary,
  open,
}: {
  data: QuantumData
  electronic: Electrons
  boundary: Boundary
  open?: (id: string) => void
}) {
  const [section, show] = useState(0)
  const [settings, setSettings] = useState<Parameters>(() => defaults(data))
  const reader = useQuantumImport((raw) => setSettings(reopen(data, raw)))
  const result = useMemo(() => calculate(data, settings), [data, settings])
  const change = (patch: Partial<Parameters>) => {
    reader.cancel()
    setSettings((prior) => ({ ...prior, ...patch }))
  }
  const props = { data, settings, result, change }
  const { source } = data
  const last = densityChoice(data, settings.densityMesh).source
  return (
    <>
      <div className="sp-heading">
        <div>
          <h2>Quantum simulation</h2>
          <p>
            {section === 4
              ? 'Cubic silicon carbide and diamond · JARVIS-DFT reference cells'
              : section === 3
                ? 'Audit existing electronic and vibrational calculations.'
                : 'Diamond silicon · ' +
                  source.material +
                  ' · ' +
                  Math.cbrt(4 * source.volume_A3).toFixed(4) +
                  ' Å cubic lattice'}
          </p>
        </div>
        {section < 3 && (
          <div className="sp-row">
            {open && (
              <button className="sp-link" onClick={() => open(source.material)}>
                View silicon structure
              </button>
            )}
            <Export
              label="Export quantum run"
              action={() =>
                save(
                  'spectra-si-run.json',
                  JSON.stringify(packet(data, settings)),
                  'application/json',
                )
              }
            />
          </div>
        )}
      </div>
      <div role="group" className="sp-segment" aria-label="Quantum study">
        {sections.slice(0, data.references?.length ? 5 : 4).map((label, i) => (
          <button
            key={label}
            aria-pressed={section === i}
            onClick={() => show(i)}
          >
            {label}
          </button>
        ))}
      </div>
      {section < 2 && <SiliconSpectrum {...props} vibration={section === 1} />}
      {section === 2 && <ConvergenceReview {...props} />}
      {section === 4 ? (
        <ReferenceStudy data={data} open={open} />
      ) : section === 3 ? (
        <CandidateChecks
          electronic={electronic}
          boundary={boundary}
          open={open}
        />
      ) : (
        <>
          <section className="sp-panel">
            <h3>Reproduce this study</h3>
            <p>
              GPAW calculated the fixed-cell PAW-PBE spectra in advance. The
              browser recalculates the densities of states, fits and thermal
              response from the saved numbers.
            </p>
            <div className="sp-fields">
              <RunPicker label="Reopen a quantum run locally" reader={reader} />
              <div className="sp-row" style={{ justifyContent: 'flex-start' }}>
                <Export
                  label="Path CSV"
                  action={() =>
                    save(
                      'spectra-si-path.csv',
                      pathCSV(data, result),
                      'text/csv',
                    )
                  }
                />
                <Export
                  label="DOS CSV"
                  action={() =>
                    save(
                      'spectra-si-density.csv',
                      densityCSV(result),
                      'text/csv',
                    )
                  }
                />
              </div>
            </div>
            <small role="status">
              {reader.message ||
                'The JSON includes both spectra, force samples and settings. Reopening verifies the data and recomputes the results on this device.'}
            </small>
            <details>
              <summary>Calculation settings and source</summary>
              <p>
                We put the Alexandria primitive cell in standard face-centered
                cubic axes at its reported volume. The electronic path follows
                L–Γ–X–W–K–Γ with {data.path.fractional.length} points. It uses
                the fixed density from a {last.mesh}³ Γ-centered mesh,{' '}
                {last.cutoff_eV} eV plane-wave cutoff and 0.01 eV Fermi
                smearing.
              </p>
              <p>
                Phonon forces use a separate {data.phonons[0].mesh}³ Γ-centered
                mesh and {data.phonons[0].cutoff_eV} eV cutoff for the 16-atom
                supercell. The isotope control changes every mass equally at
                fixed force constants. No spin–orbit, quasiparticle or
                anharmonic correction is included.
              </p>
              <p>
                Rebuild with{' '}
                <code>python -m research.quantum cache output.json</code>.
                Versions include GPAW {data.versions.gpaw}, PAW data{' '}
                {data.versions['gpaw-data']}, ASE {data.versions.ase} and
                Phonopy {data.versions.phonopy}.
                {data.refinement && (
                  <>
                    {' '}
                    The saved run includes the PAW file hashes and Libxc version{' '}
                    {data.refinement.runtime.libxc}.
                  </>
                )}
              </p>
              <p>
                <Reference href="https://doi.org/10.1088/2515-7639/ae6620">
                  {source.attribution}
                </Reference>
                {' · '}
                <Reference href={source.license}>CC BY 4.0</Reference>
                {' · '}
                <Reference href={source.source_url}>
                  Shard {source.shard}, zero-based row {source.ordinal}
                </Reference>
              </p>
              <p className="sp-note">
                Source SHA-256 <code>{source.sha256}</code>
              </p>
            </details>
          </section>
        </>
      )}
    </>
  )
}
