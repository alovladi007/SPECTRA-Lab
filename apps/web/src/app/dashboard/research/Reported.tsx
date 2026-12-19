import React from 'react'
import { fmt, pct, Reference } from './common'
interface Entry {
  n: number
  median: number
  examples: [number, string][]
}
export interface Reports {
  info: {
    rows: number
    accepted: number
    formulas: number
    repeated: number
    doi: string
    all: {
      n: number
      systems: number
      positive: number
      blind?: { ap: number }
      uniform?: { ap: number }
      empirical?: { ap: number }
      ci?: { blind_minus_uniform: number[] }
    }
  }
  catalog: Record<string, Entry>
}
export function reduceKey(formula: string) {
  const parsed = [...formula.matchAll(/([A-Z][a-z]?)([1-9][0-9]{0,3})?/g)]
  if (
    !parsed.length ||
    parsed.length > 12 ||
    parsed.map((m) => m[0]).join('') !== formula ||
    new Set(parsed.map((m) => m[1])).size !== parsed.length
  )
    return ''
  const gcd = (a: number, b: number): number => (b === 0 ? a : gcd(b, a % b))
  const counts = parsed.map((p) => Number(p[2] || 1))
  const d = counts.reduce(gcd)
  return parsed
    .map((p, i) => [p[1], String(counts[i] / d)])
    .sort((a, b) => (a[0] < b[0] ? -1 : 1))
    .map((row) => row.join(''))
    .join('')
}
export function Reported({
  reports,
  formula,
}: {
  reports: Reports
  formula: string
}) {
  const entry = reports.catalog[reduceKey(formula)],
    info = reports.info,
    t = info.all
  return (
    <section className="sp-panel">
      <h3>Reported gaps · {formula}</h3>
      {entry ? (
        <>
          <p>
            The median of {fmt(entry.n)} paper-level values is{' '}
            <b>{entry.median.toFixed(3)} eV</b>. The examples below span the
            extracted range. Follow each DOI to check the material, measurement
            method and temperature.
          </p>
          <div className="sp-scroll">
            <table>
              <thead>
                <tr>
                  <th>Sampled report</th>
                  <th>Extracted gap</th>
                  <th>DOI</th>
                </tr>
              </thead>
              <tbody>
                {entry.examples.map(([v, doi], i) => (
                  <tr key={doi}>
                    <td>
                      {!i
                        ? 'Lowest'
                        : i === entry.examples.length - 1
                          ? 'Highest'
                          : 'Middle'}
                    </td>
                    <td>{v} eV</td>
                    <td>
                      <Reference href={'https://doi.org/' + doi}>
                        {doi}
                      </Reference>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      ) : (
        <p>
          No multi-paper entry here. The catalog covers {fmt(info.repeated)}{' '}
          reduced formulas with two or more qualifying DOIs. A missing entry
          gives no evidence of novelty.
        </p>
      )}
      <p className="sp-note">
        These are automatically extracted values. They can mix theory,
        measurements, other phases and unrelated numbers. Different papers can
        repeat the same result. Do not use these values as certified properties.
      </p>
      <details>
        <summary>Literature transfer check</summary>
        <p>
          Of {fmt(info.rows)} records from{' '}
          <Reference href={'https://doi.org/' + info.doi}>
            Dong et al.
          </Reference>
          , {fmt(info.accepted)} passed the formula, unit, parser and DOI
          filters. Each paper contributes one median per formula. The ranking
          check excludes all chemical systems in the Matbench study and uses the
          unseen computational test partition.
        </p>
        <p>
          That left {t.n} formulas across {t.systems} systems, with {t.positive}{' '}
          above or at the 0.5 eV cutoff. The high positive fraction (
          {pct(t.positive / t.n)}) makes the average precisions here difficult
          to compare with those on Matbench.
        </p>
        {t.blind && t.uniform && t.empirical && t.ci && (
          <p>
            Average precision was {pct(t.blind.ap)} for composition alone,{' '}
            {pct(t.uniform.ap)} with equal weights and {pct(t.empirical.ap)}{' '}
            with training frequencies. The 95% paired interval for composition
            alone minus equal weighting spans{' '}
            {t.ci.blind_minus_uniform
              .map((x) => (x * 100).toFixed(2))
              .join(' to ')}{' '}
            percentage points. This check does not establish a winner.
          </p>
        )}
      </details>
    </section>
  )
}
