import React, { useState } from 'react'
import { Export, fmt, Stat, Reference, save } from './common'

interface Delta {
  threshold: number
  paired: number
  prior: number
  current: number
  both: number
  dropped: number
  added: number
}
interface Residual {
  groups: number
  within_0_12_meV: number[]
  median_residual_meV: number[]
}
interface Example {
  id: string
  formula: string
  old_hull: number
  hull: number
  above_formation: number
  above_divided_total: number
}
export interface AuditData {
  inputs: Record<string, [string, string]>
  reference: number
  current: number
  all_pairs: Delta
  screen: Delta[]
  both_gaps: Delta
  unchanged_formation: number
}
export interface Hulls {
  normalization: Record<'prior' | 'current', Residual>
  additional: Record<
    string,
    { n: number; median_absolute_eV: number; within_1_meV: number }
  >
  examples: Example[]
}
export function Audit({ audit, hulls }: { audit: AuditData; hulls: Hulls }) {
  const [i, switchCut] = useState(1),
    row = audit.screen[i]
  const n = hulls.normalization
  return (
    <>
      <div className="sp-heading">
        <div>
          <h2>Release sensitivity audit</h2>
          <p>
            What changes when the same material screening rule runs on two
            database releases?
          </p>
        </div>
        <Export
          action={() =>
            save(
              'SPECTRA-hull-audit.json',
              JSON.stringify({ audit, hulls }, null, 2),
            )
          }
        />
      </div>
      <section className="sp-panel">
        <div className="sp-row">
          <h3>Reported hull cutoff</h3>
          <div className="sp-segment">
            {audit.screen.map((d, j) => (
              <button
                aria-pressed={i === j}
                key={j}
                onClick={() => switchCut(j)}
              >
                {1000 * d.threshold} meV
              </button>
            ))}
          </div>
        </div>
        <div className="sp-stats">
          <Stat
            label="Shared records screened"
            value={fmt(row.paired)}
            detail="0.5–3 eV OptB88vdW"
          />
          <Stat
            label="Changed decision"
            value={fmt(row.dropped + row.added)}
            detail={fmt(row.dropped) + ' out · ' + fmt(row.added) + ' in'}
          />
          <Stat
            label="Pass both releases"
            value={fmt(row.both)}
            detail="Per-atom interpretation"
          />
        </div>
        {(['prior', 'current'] as const).map((key, j) => (
          <div className="sp-budget" key={key}>
            <span>{j ? '2025 file' : '2022 file'}</span>
            <span className="sp-meter">
              <span style={{ width: (100 * row[key]) / row.paired + '%' }} />
            </span>
            <b>{fmt(row[key])}</b>
          </div>
        ))}
        <p>
          All {fmt(audit.all_pairs.paired)} shared JARVIS IDs had unchanged
          stored geometry and gap. The {fmt(audit.unchanged_formation)} selected
          structures also had unchanged formation energies. The comparison
          treats the reported <code>ehull</code> field as eV/atom in both files.
        </p>
        <p className="sp-warning">
          Use independent hull calculations before ruling out a material. These
          discrepancies point to a possible change in normalization or reference
          conventions. The cause has not been confirmed by the data provider.
        </p>
      </section>
      <div className="sp-layout">
        <section className="sp-panel">
          <h3>Same-composition test</h3>
          <p>
            At fixed composition, a common per-atom hull baseline cancels. The
            range of formation energy minus hull distance should be close to
            zero. We tested {fmt(n.prior.groups)} multielement compositions with
            at least 50 meV/atom between polymorphs.
          </p>
          <div className="sp-scroll">
            <table>
              <thead>
                <tr>
                  <th>Median range</th>
                  <th>2022</th>
                  <th>2025</th>
                </tr>
              </thead>
              <tbody>
                {['E − hull', 'E / N − hull'].map((name, j) => (
                  <tr key={j}>
                    <td>{name}</td>
                    <td>{n.prior.median_residual_meV[j].toFixed(3)} meV</td>
                    <td>{n.current.median_residual_meV[j].toFixed(3)} meV</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="sp-note">
            E is formation energy per atom. N is the number of atoms in the
            reduced formula. Dividing by N again is a diagnostic counterfactual,
            unsuitable for stability screening.
          </p>
        </section>
        <section className="sp-panel">
          <h3>Independent reconstruction</h3>
          <p>
            For each composition, a linear program minimizes the energy of
            mixtures with matching atomic fractions. Only entries in the later
            release compete.
          </p>
          <p>
            Across {fmt(hulls.additional.total.n)} additional IDs, the median
            absolute discrepancy was{' '}
            {hulls.additional.total.median_absolute_eV.toFixed(4)} eV using
            total energy per atom and{' '}
            {hulls.additional.divided_total.median_absolute_eV.toFixed(4)} eV
            after the diagnostic division. That still leaves unexplained
            residuals.
          </p>
        </section>
      </div>
      <section className="sp-panel">
        <h3>Reference checks</h3>
        <div className="sp-scroll">
          <table>
            <thead>
              <tr>
                <th>Material</th>
                <th>JARVIS ID</th>
                <th>2022 field</th>
                <th>2025 field</th>
                <th>Reconstructed (eV/atom)</th>
              </tr>
            </thead>
            <tbody>
              {hulls.examples.map((r) => (
                <tr key={r.id}>
                  <td>{r.formula}</td>
                  <td>{r.id}</td>
                  <td>{r.old_hull}</td>
                  <td>{r.hull}</td>
                  <td>{r.above_formation.toFixed(5)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="sp-note">
          Computed from the{' '}
          <Reference href="https://doi.org/10.6084/m9.figshare.6815699.v11">
            JARVIS-DFT bulk archive
          </Reference>
          , files 38521619 and 64391379. The exported audit includes source
          checksums. An incomplete phase set can underestimate decomposition
          risk.
        </p>
      </section>
    </>
  )
}
