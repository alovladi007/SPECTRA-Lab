import React, { useState } from 'react'
import { Export, Stat, save, pct, fmt } from './common'

const names = {
  base: 'Qwen2.5 0.5B Instruct',
  lora: 'Qwen + LoRA',
  ngram: 'Character n-grams',
  combined: 'Combined scores',
}
type Model = keyof typeof names
type Pair = [number, number]
type Counts = { n: number; positive: number }
type Interval = { ap: Pair; precision10: Pair }
type Review = {
  budget: number
  expected_hits: number
  precision: number
  recall: number
  tied: number
  needed: number
}
type Bin = { bin: number; n: number; predicted: number; observed: number }
export type LanguageStudy = {
  schema: 'spectra.lm-transfer.v1'
  calibration: Counts
  test: Counts
  constant_brier: number
  models: Record<
    Model,
    {
      ap: number
      roc_auc: number
      brier: number
      reviews: Record<string, Review>
      reliability: Bin[]
      calibration: { intercept: number; weights: number[] }
    }
  >
  intervals: {
    replicates: number
    models: Record<Model, Interval>
    comparisons: Record<string, Interval>
  }
  provenance: {
    checkpoint: string
    train_rows: number
    train_systems: number
    selected_epoch: number
    database: string
    scores: string
  }
}
const pairs: [Model, Model][] = [
  ['lora', 'base'],
  ['lora', 'ngram'],
  ['combined', 'lora'],
  ['combined', 'ngram'],
]
const keys = Object.keys(names) as Model[]
const ci = (pair: Pair) => pair.map((x) => pct(x, 1)).join(' to ')
const delta = (pair: Pair) =>
  pair.map((x) => (100 * x).toFixed(1)).join(' to ') + ' percentage points'
export function LanguageTransfer({ study }: { study: LanguageStudy }) {
  const [review, choose] = useState('10'),
    [method, change] = useState<Model>('lora')
  const { models, intervals, calibration, test, provenance } = study
  const selected = models[method],
    sample = selected.reviews[review]
  const difference = intervals.comparisons.lora_minus_ngram.ap
  return (
    <section className="sp-panel" aria-label="Language model transfer">
      <div className="sp-row">
        <h3>Gap ranking on new chemical systems</h3>
        <Export
          label="Export transfer study"
          action={() =>
            save(
              'SPECTRA-gap-transfer.json',
              JSON.stringify(
                { ...study, view: { model: method, reviewPercent: +review } },
                null,
                2,
              ),
              'application/json',
            )
          }
        />
      </div>
      <p>
        Can the frozen models prioritize materials beyond their original
        Alexandria shard? This study takes one PBE calculation per new chemical
        system and asks whether its gap is at least 0.5 eV.
      </p>
      <div className="sp-stats">
        <Stat
          label="Held-out systems"
          value={fmt(test.n)}
          detail={fmt(test.positive) + ' at or above threshold'}
        />
        <Stat
          label="Test prevalence"
          value={pct(test.positive / test.n, 1)}
          detail="Expected precision under random ordering"
        />
        <Stat
          label="Calibration systems"
          value={fmt(calibration.n)}
          detail={fmt(calibration.positive) + ' at or above 0.5 eV'}
        />
      </div>
      <div className="sp-row">
        <label>
          Review budget
          <select
            aria-label="Transfer review budget"
            value={review}
            onChange={(e) => choose(e.target.value)}
          >
            {Object.keys(selected.reviews).map((k) => (
              <option key={k} value={k}>
                Top {k}%
              </option>
            ))}
          </select>
        </label>
        <label>
          Inspect model
          <select
            aria-label="Transfer model"
            value={method}
            onChange={(e) => change(e.target.value as Model)}
          >
            {keys.map((k) => (
              <option key={k} value={k}>
                {names[k]}
              </option>
            ))}
          </select>
        </label>
      </div>
      <div className="sp-scroll">
        <table>
          <thead>
            <tr>
              <th>Ranking</th>
              <th>Average precision</th>
              <th>95% interval</th>
              <th>ROC AUC</th>
              <th>Precision at {review}%</th>
              {review === '10' && <th>95% precision interval</th>}
              <th>Recall</th>
              <th>Brier score</th>
            </tr>
          </thead>
          <tbody>
            {keys.map((k) => {
              const m = models[k],
                r = m.reviews[review]
              return (
                <tr
                  key={k}
                  style={{ background: k === method ? '#e9f5f3' : undefined }}
                >
                  <td>
                    <button className="sp-link" onClick={() => change(k)}>
                      {names[k]}
                    </button>
                  </td>
                  <td>{pct(m.ap)}</td>
                  <td>{ci(intervals.models[k].ap)}</td>
                  <td>{m.roc_auc.toFixed(4)}</td>
                  <td>{pct(r.precision, 1)}</td>
                  {review === '10' && (
                    <td>{ci(intervals.models[k].precision10)}</td>
                  )}
                  <td>{pct(r.recall, 1)}</td>
                  <td>{m.brier.toFixed(4)}</td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
      <p>
        <b>{names[method]}</b> returns an expected{' '}
        {sample.expected_hits.toFixed(1)} hits among {fmt(sample.budget)}{' '}
        reviews.{' '}
        {sample.tied > sample.needed
          ? 'The cutoff admits ' +
            fmt(sample.needed) +
            ' of ' +
            fmt(sample.tied) +
            ' tied systems. The expectation averages over random tie breaking.'
          : 'The cutoff includes the entire boundary group.'}
      </p>
      <p>
        The paired 95% interval for average precision of the adapter minus
        character n-grams is {delta(difference)}.{' '}
        {difference[0] <= 0 && difference[1] >= 0
          ? 'The interval includes zero.'
          : difference[1] < 0
            ? 'The character model ranked better on this cohort.'
            : 'The adapter ranked better on this cohort.'}
      </p>
      <details>
        <summary>Compare rankings with paired intervals</summary>
        <p>
          The first method minus the second, in percentage points. The intervals
          use the same resampled systems for both methods. The top tenth stays
          fixed here when you change the review budget above.
        </p>
        <div className="sp-scroll">
          <table aria-label="Paired performance differences">
            <thead>
              <tr>
                <th>Comparison</th>
                <th>Average precision</th>
                <th>95% interval</th>
                <th>Precision at 10%</th>
                <th>95% interval</th>
              </tr>
            </thead>
            <tbody>
              {pairs.map(([a, b]) => {
                const pair = intervals.comparisons[a + '_minus_' + b]
                const gap = (x: number, y: number) => ((x - y) * 100).toFixed(2)
                return (
                  <tr key={a + '-' + b}>
                    <td>
                      {names[a]} − {names[b]}
                    </td>
                    <td>{gap(models[a].ap, models[b].ap)}</td>
                    <td>{delta(pair.ap)}</td>
                    <td>
                      {gap(
                        models[a].reviews['10'].precision,
                        models[b].reviews['10'].precision,
                      )}
                    </td>
                    <td>{delta(pair.precision10)}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      </details>
      <details style={{ marginTop: 16 }}>
        <summary>Calibration and reliability · {names[method]}</summary>
        <p>
          The diagonal indicates equality between predicted and observed rates.
          Marker area increases with the number of systems. Empty bins are
          omitted.
        </p>
        <svg
          role="img"
          aria-label="Predicted probability against observed rate"
          viewBox="0 0 340 260"
          style={{
            display: 'block',
            width: '100%',
            maxWidth: 430,
            margin: 'auto',
          }}
        >
          <g fill="#466073" fontSize="11">
            {[0, 0.25, 0.5, 0.75, 1].map((n) => (
              <g key={n}>
                <line
                  x1={62 + n * 200}
                  x2={62 + n * 200}
                  y1="18"
                  y2="218"
                  stroke="#dbe4e9"
                />
                <line
                  x1="62"
                  x2="262"
                  y1={218 - n * 200}
                  y2={218 - n * 200}
                  stroke="#dbe4e9"
                />
                <text x={62 + n * 200} y="234" textAnchor="middle">
                  {pct(n, 0)}
                </text>
                <text x="53" y={222 - n * 200} textAnchor="end">
                  {pct(n, 0)}
                </text>
              </g>
            ))}
            <text x="162" y="254" textAnchor="middle">
              Predicted probability
            </text>
            <text transform="translate(12 118) rotate(-90)" textAnchor="middle">
              Observed rate
            </text>
          </g>
          <line
            x1="62"
            x2="262"
            y1="218"
            y2="18"
            stroke="#687e8f"
            strokeDasharray="5 4"
          />
          {selected.reliability.map((b) => (
            <circle
              key={b.bin}
              cx={62 + b.predicted * 200}
              cy={218 - b.observed * 200}
              r={Math.max(3, 12 * Math.sqrt(b.n / test.n))}
              fill="#00756c"
              stroke="#fff"
              fillOpacity=".85"
            >
              <title>
                {fmt(b.n)} systems · {pct(b.predicted)} predicted ·{' '}
                {pct(b.observed)} observed
              </title>
            </circle>
          ))}
        </svg>
        <div className="sp-scroll">
          <table>
            <thead>
              <tr>
                <th>Probability bin</th>
                <th>Systems</th>
                <th>Predicted</th>
                <th>Observed</th>
              </tr>
            </thead>
            <tbody>
              {selected.reliability.map((b) => (
                <tr key={b.bin}>
                  <td>
                    {10 * b.bin}–{10 * (b.bin + 1)}%
                  </td>
                  <td>{fmt(b.n)}</td>
                  <td>{pct(b.predicted)}</td>
                  <td>{pct(b.observed)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p>
          Lower Brier scores indicate smaller probability errors. Predicting the
          calibration prevalence on every test row gives{' '}
          {study.constant_brier.toFixed(4)}. Logistic calibration and the
          three-score combination use only the calibration systems. Each
          individual ranking uses the original decision score.
        </p>
      </details>
      <p className="sp-note">
        Training used {fmt(provenance.train_rows)} balanced examples from{' '}
        {fmt(provenance.train_systems)} systems. The calibration and test sets
        exclude every system present in the development shard. Intervals
        resample test systems {fmt(intervals.replicates)} times with fixed
        models. These are retrospective computational labels. They do not
        establish experimental accuracy or general conversational ability.
      </p>
    </section>
  )
}
