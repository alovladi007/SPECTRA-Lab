import React from 'react'
import { fmt, pct, Reference } from './common'
interface Batch {
  n: number
  exact: number
  top1: number
  top5: number
  above: number
  wrongAbove: number
  mean: number | null
  second: number
  misses: number
}
export interface Example {
  source: string
  key: string
  start: number
  values: number[]
  represented: boolean
  wavelength: number
  secondary?: string | null
  winner: string
  score: number
  correct: boolean
}
interface Alarm {
  falseAlarms: number
  held: number
  positives: number
  accepted: number
  correct: number
}
export interface Cut {
  n: number
  rank: number
  threshold: number
  baseline: Alarm
  test: Alarm
}
export interface Measurements {
  index: [string, string, number[]][]
  calibration: Record<'opxrd' | 'xbandgap', Cut>
  source_sha256: string
  counts: Record<string, number>
  formulas: number
  recomputed: number
  doi: string
  summary: Record<
    'repeat' | 'within' | 'unseen' | 'external' | 'outside',
    Batch
  >
  examples: Example[]
}
const rate = (v: number, total: number) => (total ? pct(v / total, 1) : '—')
const title = {
  within: 'Supplied structures included',
  repeat: 'Own file withheld · same formula available',
  unseen: 'All same-formula structures withheld',
  external: 'XBandgap · matching formula available',
  outside: 'XBandgap · formula absent',
}
export function Measured({
  audit,
  choose,
}: {
  audit: Measurements
  choose: (v: Example) => void
}) {
  const { counts, summary } = audit
  return (
    <section className="sp-panel">
      <h3>Measured powder scans</h3>
      <p>
        We retained {fmt(counts.accepted)} distinct scans for{' '}
        {fmt(audit.formulas)} reduced formulas. Each has a single labeled phase
        and a primary wavelength near Cu Kα. The solver compares only the
        measured interval.
      </p>
      <p>
        Load an example to test the XBandgap library. The reported formula comes
        from the source structure. The search does not use it.
      </p>
      <div className="sp-segment">
        {audit.examples.map((x) => (
          <button key={x.source} onClick={() => choose(x)}>
            {x.key} · {x.represented ? 'in library' : 'absent'} ·{' '}
            {x.source.split('/').pop()?.replace('.json', '')}
          </button>
        ))}
      </div>
      <div className="sp-scroll">
        <table>
          <thead>
            <tr>
              <th>Reference set</th>
              <th>Scored</th>
              <th>Formula ranked first</th>
              <th>In first five</th>
              <th>Wrong formula at ≥0.80</th>
            </tr>
          </thead>
          <tbody>
            {(
              ['within', 'repeat', 'unseen', 'external', 'outside'] as const
            ).map((key) => {
              const r = summary[key],
                missing = key === 'unseen' || key === 'outside'
              return (
                <tr key={key}>
                  <td>{title[key]}</td>
                  <td>{fmt(r.n)}</td>
                  <td>{missing ? 'Unavailable' : rate(r.top1, r.n)}</td>
                  <td>{missing ? 'Unavailable' : rate(r.top5, r.n)}</td>
                  <td>
                    {r.wrongAbove} / {r.n}
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
      <p className="sp-warning">
        Formula agreement does not identify a polymorph. Some reference
        structures may have been refined using the measured scan. The first
        three tests use {fmt(audit.recomputed)} patterns simulated from supplied
        structures. The last two use the separate XBandgap library. The counts
        of wrong matches use all scored scans as their denominator.
      </p>
      <h3>When a formula is missing</h3>
      <p>
        A strong cosine can occur by chance. We withheld every reference for the
        reported formula in the opXRD test. For XBandgap we used formulas
        already absent. Each formula contributes its highest false score. We
        separated calibration and test sets by element combination.
      </p>
      <div className="sp-scroll">
        <table>
          <thead>
            <tr>
              <th>Reference</th>
              <th>Calibration formulas</th>
              <th>Cutoff</th>
              <th>False calls above 0.80</th>
              <th>Above new cutoff</th>
            </tr>
          </thead>
          <tbody>
            {(['opxrd', 'xbandgap'] as const).map((id) => {
              const c = audit.calibration[id]
              return (
                <tr key={id}>
                  <td>{id === 'opxrd' ? 'opXRD' : 'XBandgap'}</td>
                  <td>{c.n}</td>
                  <td>{c.threshold.toFixed(4)}</td>
                  <td>
                    {c.baseline.falseAlarms} / {c.test.held}
                  </td>
                  <td>
                    {c.test.falseAlarms} / {c.test.held}
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
      <p>
        With source structures restored to opXRD,{' '}
        {audit.calibration.opxrd.test.correct} of{' '}
        {audit.calibration.opxrd.test.positives} held-out scans cleared the
        cutoff with the correct formula.{' '}
        {audit.calibration.opxrd.test.accepted -
          audit.calibration.opxrd.test.correct}{' '}
        cleared it with a wrong formula. The repeat test excludes the original
        file but may include a duplicate structure or scans from the same study.
      </p>
      <p className="sp-note">
        Each cutoff uses the calibration score at rank ⌈0.95 × (n + 1)⌉ in
        ascending order. A score must exceed it. The test counts are empirical,
        with no guarantee for other instruments, mixtures or materials.
      </p>
      <details>
        <summary>Selection and sources</summary>
        <p>
          Fixed single-phase search with a 0.10° peak width and ±0.30° offset.
          Source labels can be incomplete, and secondary wavelengths are not
          modeled. Each pattern is normalized to its peak intensity and
          resampled at 0.05°. Rows lacking resolved features or matching angular
          support can be unscorable. Multiple scans may share a material.
        </p>
        <div className="sp-scroll">
          <table>
            <thead>
              <tr>
                <th>Screening outcome</th>
                <th>Scans</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(counts).map(([k, n]) => (
                <tr key={k}>
                  <td>{k.replaceAll('_', ' ')}</td>
                  <td>{fmt(n)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p>
          Source{' '}
          <Reference href={'https://doi.org/' + audit.doi}>
            Hollarek and Friederich · opXRD
          </Reference>{' '}
          under{' '}
          <Reference href="https://creativecommons.org/licenses/by/4.0/">
            CC BY 4.0
          </Reference>
          . SPECTRA selected, transformed and reanalyzed the records. Source
          file identifiers are included in exports.
        </p>
      </details>
    </section>
  )
}
