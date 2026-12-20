import { SymmetryReview } from './SymmetryReview'
import { ScreeningReview } from './ScreeningReview'
import type { ScreeningData } from './screening'
import type { Symmetry } from './crystal'
import { Reported, Reports } from './Reported'
import { Transfer, TransferData } from './Transfer'
import React, { useState } from 'react'
import { pct, fmt, Stat, Export, save } from './common'
import { predict, Ensemble, LM, Metrics, Metric, BlindNet } from './crystal'
export interface Strata {
  controls: {
    cluster_95_interval: number[]
    test_systems: number
    permuted_ap: number
    sg_only_ap: number
  }
  [key: string]: unknown
}
const tasks = ['PBE gap ≥ 0.5 eV', 'Hull ≤ 50 meV/atom', 'Both criteria']
export function Models({
  net,
  symmetry,
  transfer,
  blind,
  reported,
  report,
  lms,
  screening,
  strata,
}: {
  net: Ensemble
  symmetry: Symmetry
  transfer: TransferData
  blind: BlindNet
  reported: Reports
  report: Metrics
  lms: LM[]
  screening: ScreeningData
  strata: Strata
}) {
  const [formula, setFormula] = useState('GaN'),
    [sg, change] = useState('186')
  const scores = predict(net, formula, Number(sg))
  const candidate = React.useRef<HTMLInputElement>(null)
  const controls = strata.controls
  const metric = (label: string, v: Metric) => (
    <tr key={label}>
      <td>{label}</td>
      <td>{pct(v.prevalence)}</td>
      <td>{pct(v.ap)}</td>
      <td>{pct(v.precision_at_10pct)}</td>
      <td>{v.roc_auc.toFixed(3)}</td>
    </tr>
  )
  const header = (
    <thead>
      <tr>
        <th>Task or model</th>
        <th>Base rate</th>
        <th>Average precision</th>
        <th>Precision at 10%</th>
        <th>ROC AUC</th>
      </tr>
    </thead>
  )
  return (
    <>
      <div className="sp-heading">
        <div>
          <h2>Composition models</h2>
          <p>
            Run the three trained networks locally. No chemistry is sent to an
            external model.
          </p>
        </div>
        {scores && (
          <Export
            label="Export scores"
            action={() =>
              save(
                'SPECTRA-scores.json',
                JSON.stringify(
                  { formula, spaceGroup: Number(sg), tasks, scores, report },
                  null,
                  2,
                ),
              )
            }
          />
        )}
      </div>
      <div className="sp-layout">
        <section className="sp-panel">
          <h3>Ensemble scores</h3>
          {scores ? (
            scores.map((s, i) => (
              <div key={i} className="sp-score">
                <div className="sp-row">
                  <span>{tasks[i]}</span>
                  <b>{pct(s.mean)}</b>
                </div>
                <span className="sp-meter">
                  <span style={{ width: pct(s.mean) }} />
                </span>
                <small>
                  Model range {pct(s.min)} – {pct(s.max)}
                </small>
              </div>
            ))
          ) : (
            <p role="alert">
              Use a plain formula such as SiC and space group 1–230. All
              elements and the group must appear in training.
            </p>
          )}
          <p className="sp-note">
            Independent task scores can disagree. These rankings omit atomic
            positions, processing and defects. The range across three seeds is
            not a confidence interval. Inputs can describe impossible or
            unfamiliar crystals.
          </p>
        </section>
        <section className="sp-panel sp-tools">
          <h3>Virtual candidate</h3>
          <label>
            Formula
            <input
              ref={candidate}
              value={formula}
              onChange={(e) => setFormula(e.target.value)}
              maxLength={60}
              type="text"
            />
          </label>
          <label>
            Space group
            <input
              value={sg}
              onChange={(e) => change(e.target.value)}
              type="number"
              min={1}
              max={230}
            />
          </label>
          <p>Examples</p>
          <div className="sp-segment">
            {[
              ['GaN', 186],
              ['Si', 227],
              ['Al2O3', 167],
              ['SnTe', 225],
            ].map(([k, n]) => (
              <button
                key={k}
                onClick={() => {
                  setFormula(String(k))
                  change(String(n))
                }}
              >
                {k}
              </button>
            ))}
          </div>
          <small>
            Use each element once, with positive integer counts. No parentheses
            or fractional occupancies. The model saw{' '}
            {net.element_rows.filter(Boolean).length} elements and{' '}
            {net.space_group_rows.filter(Boolean).length} space groups.
          </small>
        </section>
      </div>
      {scores && (
        <SymmetryReview
          net={net}
          model={symmetry}
          formula={formula}
          sg={Number(sg)}
          load={(f, s) => {
            setFormula(f)
            change(String(s))
          }}
        />
      )}
      <section className="sp-panel">
        <h3>Held-out chemical systems</h3>
        <div className="sp-stats">
          <Stat label="Training" value={fmt(report.train)} />
          <Stat label="Validation" value={fmt(report.validation)} />
          <Stat label="Test" value={fmt(report.test)} />
        </div>
        <p>
          All structures with the same set of elements stay together. This tests
          predictions for unseen combinations of elements in Alexandria PBE.
        </p>
        <div className="sp-scroll">
          <table>
            {header}
            <tbody>
              {(['gap', 'hull', 'joint'] as const).map((k, i) =>
                metric(tasks[i], report.metrics[k]),
              )}
            </tbody>
          </table>
        </div>
        <p className="sp-note">
          Joint task · The space group alone gives {pct(controls.sg_only_ap)}{' '}
          average precision. Shuffling labels gives {pct(controls.permuted_ap)}.
          Resampling {fmt(controls.test_systems)} held-out chemical systems
          gives a 95% interval of{' '}
          {controls.cluster_95_interval.map((x) => pct(x)).join(' to ')} for
          precision among the original top 10%.
        </p>
        <details>
          <summary>Joint performance by number of elements</summary>
          <div className="sp-scroll">
            <table>
              {header}
              <tbody>
                {['one or two', 'three', 'four or more'].map((k) =>
                  metric(k, (strata[k] as Metrics).metrics.joint),
                )}
              </tbody>
            </table>
          </div>
        </details>
      </section>
      <Transfer blind={blind} formula={formula} net={net} report={transfer} />
      <Reported reports={reported} formula={formula} />
      <ScreeningReview
        data={screening}
        load={(key, group) => {
          setFormula(key)
          change(String(group))
          candidate.current?.focus()
          candidate.current?.scrollIntoView({ block: 'center' })
        }}
      />
      {lms.map((lm) => (
        <section key={lm.base} className="sp-panel">
          <h3>{lm.base} · gap ranking</h3>
          <p>
            Low-rank adaptation trained {fmt(lm.trainable)} of{' '}
            {fmt(lm.parameters)} parameters on {fmt(lm.train_rows)} balanced
            examples. A constrained yes/no task scores the PBE gap threshold
            from formula and space group. The test has {fmt(lm.lora.n)} rows
            across {fmt(lm.test_systems)} held-out systems.
          </p>
          <div className="sp-scroll">
            <table>
              {header}
              <tbody>
                {metric('Base model', lm.baseline)}
                {metric('Character n-grams', lm.ngram)}
                {metric('LoRA adapter', lm.lora)}
              </tbody>
            </table>
          </div>
          <p className="sp-note">
            Offline evaluation. These models use a smaller subset than the
            composition networks. Compare scores only within the same test set.
            Selected epoch {lm.selected_epoch}. Resampling whole chemical
            systems 1,000 times gives a 95% interval of{' '}
            {lm.bootstrap.lora_ap.map((v) => pct(v, 1)).join(' to ')} for
            adapter average precision. Its difference from the character model
            spans{' '}
            {lm.bootstrap.gain_over_ngram
              .map((v) => (v * 100).toFixed(1))
              .join(' to ')}{' '}
            percentage points.
          </p>
        </section>
      ))}
    </>
  )
}
