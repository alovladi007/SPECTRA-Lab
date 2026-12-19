import React, { useMemo, useState } from 'react'
import { unknownGroup, compositionOnly, BlindNet, Ensemble } from './crystal'
import { Export, save, pct, fmt } from './common'

interface Result {
  n: number
  systems: number
  positive: number
  ap: number
  auc: number
  tp: number
  fp: number
  fn: number
  hits: number
  top: number
}
export interface TransferData {
  source: string
  rows: number
  groups: number
  cohorts: {
    test: {
      empirical: Result
      blind: Result
      uniform: Result
      prior_shifts: number
      contrast_ap: number
      ci: { minus_uniform: number[]; blind_minus_uniform: number[] }
    }
  }
}
const methods = ['empirical', 'uniform', 'blind'] as const
const label = {
  empirical: 'Training frequency',
  uniform: 'Equal weights',
  blind: 'Composition only',
}
export function Transfer({
  net,
  blind,
  formula,
  report,
}: {
  net: Ensemble
  blind: BlindNet
  formula: string
  report: TransferData
}) {
  const comparison = useMemo(() => {
    const a = unknownGroup(net, formula),
      b = compositionOnly(net, blind, formula)
    return a && b ? { ...a, blind: b[0].mean } : null
  }, [net, formula, blind])
  const [method, choose] = useState<(typeof methods)[number]>('uniform')
  const test = report.cohorts.test
  const count = test.uniform
  return (
    <section className="sp-panel">
      <div className="sp-heading">
        <h3>When the space group is unknown</h3>
        {comparison && (
          <Export
            label="Export group scores"
            action={() =>
              save(
                'SPECTRA-space-groups.json',
                JSON.stringify(
                  {
                    formula,
                    task: 'PBE gap ≥ 0.5 eV',
                    method,
                    ...comparison,
                    benchmark: report,
                  },
                  null,
                  2,
                ),
              )
            }
          />
        )}
      </div>
      <p>
        Compare three ways to score {formula || 'a formula'} before choosing a
        crystal structure. The first two average the same {report.groups}{' '}
        predictions. The third uses three networks retrained with no space-group
        information. All ignore the group entered above.
      </p>
      {comparison && (
        <>
          <div className="sp-segment">
            {methods.map((key) => (
              <button
                key={key}
                aria-pressed={method === key}
                onClick={() => choose(key)}
              >
                {label[key]} · {pct(comparison[key])}
              </button>
            ))}
          </div>
          <div className="sp-score">
            <div className="sp-row">
              <span>{label[method]} · gap score</span>
              <b>{pct(comparison[method])}</b>
            </div>
            <span className="sp-meter">
              <span style={{ width: pct(comparison[method]) }} />
            </span>
            <small>
              {comparison.flip
                ? 'The weighting changes the decision at 0.5.'
                : 'Both weightings give the same decision at 0.5.'}{' '}
              Across groups, scores range from{' '}
              {pct(Math.min(...comparison.scores.map((x) => x.score)))} to{' '}
              {pct(Math.max(...comparison.scores.map((x) => x.score)))}.
            </small>
          </div>
        </>
      )}
      <h3>Transfer to experimental gaps</h3>
      <p>
        Of {fmt(report.rows)} Matbench compositions, {count.n} fell in the
        unseen test fold across {count.systems} chemical systems.{' '}
        {count.positive} had a reported gap of at least 0.5 eV. No method used
        experimental labels for fitting.
      </p>
      <div className="sp-scroll">
        <table>
          <thead>
            <tr>
              <th>Method</th>
              <th>Average precision</th>
              <th>ROC AUC</th>
              <th>Hits in top {count.top}</th>
              <th>True positives</th>
              <th>False positives</th>
              <th>Missed</th>
            </tr>
          </thead>
          <tbody>
            {methods.map((k) => {
              const v = test[k]
              return (
                <tr key={k}>
                  <td>{label[k]}</td>
                  <td>{pct(v.ap)}</td>
                  <td>{v.auc.toFixed(3)}</td>
                  <td>{v.hits}</td>
                  <td>{v.tp}</td>
                  <td>{v.fp}</td>
                  <td>{v.fn}</td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
      <p>
        At a 0.5 score cutoff, {test.prior_shifts} decisions changed. Equal
        weighting gained{' '}
        {((test.uniform.ap - test.empirical.ap) * 100).toFixed(1)} percentage
        points in average precision (95% paired interval{' '}
        {test.ci.minus_uniform
          .slice()
          .reverse()
          .map((x) => (-x * 100).toFixed(1))
          .join(' to ')}{' '}
        across 1,000 resamples of chemical systems). A simple electronegativity
        range ranked at {pct(test.contrast_ap)}.
      </p>
      <p>
        Training without symmetry increased average precision by{' '}
        {((test.blind.ap - test.uniform.ap) * 100).toFixed(1)} points versus
        equal weighting (paired interval{' '}
        {test.ci.blind_minus_uniform
          .map((x) => (x * 100).toFixed(1))
          .join(' to ')}
        ). This comparison was added after inspecting the two weighting methods.
        It needs replication on independent measurements.
      </p>
      <p className="sp-note">
        The neural networks learned computed PBE gaps. Neither assumption about
        crystal symmetry guarantees physical compatibility. Scores are
        uncalibrated. Polymorphs and experimental conditions can change the gap.
        This is a custom transfer test on{' '}
        <a
          href="https://doi.org/10.1038/s41524-020-00406-3"
          target="_blank"
          rel="noreferrer"
        >
          Matbench
        </a>{' '}
        using data from{' '}
        <a
          href="https://doi.org/10.1021/acs.jpclett.8b00124"
          target="_blank"
          rel="noreferrer"
        >
          Zhuo et al.
        </a>
      </p>
    </section>
  )
}
