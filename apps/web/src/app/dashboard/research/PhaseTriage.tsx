import React, { useState } from 'react'
import { Stat, Range, Export, fmt, pct, save } from './common'
import { StudyTable } from './StudyViewport'
import { review, reviewPacket, infer, type Triage } from './phaseModel'
export function PhaseTriage({
  data,
  credit,
}: {
  data: Triage
  credit: string
}) {
  const [capacity, set] = useState(196),
    [focus, pick] = useState(1)
  const rank = Math.min(focus, capacity),
    r = review(data, capacity),
    row = r.model[rank - 1]
  const result = infer(data, row),
    [id, sg, energy, gap, direct, hull] = row.witness
  const metrics = data.metrics,
    delta = metrics.spaceGroup.brier - metrics.model.brier
  const [lo, hi] = data.intervals.spaceGroup
  function download() {
    save(
      'SPECTRA-conflict-review.json',
      JSON.stringify(reviewPacket(data, capacity, rank, credit), null, 2),
      'application/json',
    )
  }
  return (
    <>
      <div className="sp-heading">
        <div>
          <h2>Conflict prediction</h2>
          <p>Which passing calculations deserve a second look?</p>
        </div>
        <Export label="Export conflict review" action={download} />
      </div>
      <section className="sp-panel">
        <h3>Review budget</h3>
        <p>
          Rank {fmt(data.splits.test.n)} held-out compositions by their
          predicted chance of a conflicting calculation. Each has a unique
          lowest-energy row that passes the near-direct screen and at least one
          alternative within 50 meV/atom.
        </p>
        <div className="sp-fields">
          <Range
            label="Compositions to review"
            min={1}
            max={data.ranking.length}
            value={capacity}
            change={(n) => {
              set(n)
              pick(Math.min(n, focus))
            }}
          />
        </div>
        <div className="sp-stats" aria-live="polite">
          <Stat
            label="Conflicts found"
            value={fmt(r.hits)}
            detail={pct(r.precision, 1) + ' of reviewed compositions'}
          />
          <Stat
            label="Share of all conflicts"
            value={pct(r.recall, 1)}
            detail={fmt(r.total - r.hits) + ' missed'}
          />
          <Stat
            label="Space-group ranking"
            value={fmt(r.priorHits)}
            detail={r.random.toFixed(1) + ' expected at random'}
          />
        </div>
        <p>
          The two rankings share {fmt(r.shared)} selections, including{' '}
          {fmt(r.sharedHits)} conflicts. Score ties use the reduced formula in
          ascending order. Changing the budget replays the same test set.
        </p>
      </section>
      <section className="sp-panel">
        <h3>Does the tie break matter?</h3>
        <p>
          Hold every selection above the cutoff fixed. The range covers all
          possible choices at the tied score. The expectation assumes uniform
          sampling without replacement.
        </p>
        <StudyTable name="Cutoff ties">
          <table>
            <thead>
              <tr>
                <th>Ranking</th>
                <th>Tied</th>
                <th>Slots left</th>
                <th>Conflicts possible</th>
                <th>Expected</th>
              </tr>
            </thead>
            <tbody>
              {[r.modelBoundary, r.priorBoundary].map((t, i) => (
                <tr key={i}>
                  <td>{i ? 'Space group' : 'Model'}</td>
                  <td>{t.tied}</td>
                  <td>{t.slots}</td>
                  <td>
                    {t.low}–{t.high}
                  </td>
                  <td>{t.expected.toFixed(1)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </StudyTable>
      </section>
      <div className="sp-layout">
        <section className="sp-panel">
          <h3>Inspect a prediction</h3>
          <div className="sp-fields">
            <Range
              label="Rank in model selection"
              min={1}
              max={capacity}
              value={rank}
              change={pick}
            />
          </div>
          <div className="sp-row">
            <b>
              {row.key} · {row.system}
            </b>
            <b>{pct(result.score, 1)} predicted conflict</b>
          </div>
          <p>
            {row.observed ? 'Mixed outcomes' : 'All calculations pass'} ·{' '}
            {row.hits} of {row.n} calculations pass. The comparison shows the
            nearest failure when present, otherwise the next calculation by
            formation energy.
          </p>
          <StudyTable name="Anchor and alternative">
            <table>
              <thead>
                <tr>
                  <th>Calculation</th>
                  <th>SG</th>
                  <th>ΔE (meV/atom)</th>
                  <th>Gap (eV)</th>
                  <th>Direct (eV)</th>
                  <th>Hull (meV/atom)</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>{row.id}</td>
                  <td>{row.sg}</td>
                  <td>0</td>
                  <td>{row.anchor[1].toFixed(4)}</td>
                  <td>{row.anchor[2].toFixed(4)}</td>
                  <td>{(row.anchor[3] * 1000).toFixed(3)}</td>
                </tr>
                <tr>
                  <td>{id}</td>
                  <td>{sg}</td>
                  <td>{(1000 * (energy - row.anchor[0])).toFixed(3)}</td>
                  <td>{gap.toFixed(4)}</td>
                  <td>{direct.toFixed(4)}</td>
                  <td>{(hull * 1000).toFixed(3)}</td>
                </tr>
              </tbody>
            </table>
          </StudyTable>
          <details>
            <summary>How the score was calculated</summary>
            <p>
              Start at {result.intercept.toFixed(3)} and add each standardized
              feature contribution. The resulting log odds are{' '}
              {result.logit.toFixed(3)}. Only the minimum-energy calculation and
              its composition enter the model.
            </p>
            <StudyTable name="Log odds contributions">
              <table>
                <thead>
                  <tr>
                    <th>Feature</th>
                    <th>Input</th>
                    <th>Log odds added</th>
                  </tr>
                </thead>
                <tbody>
                  {result.terms.map((t) => (
                    <tr key={t.name}>
                      <td>{t.name}</td>
                      <td>{t.raw.toFixed(5)}</td>
                      <td>{t.logOdds.toFixed(4)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </StudyTable>
            <small>
              Energies are in eV per atom and gaps are in eV. Cubic is the
              reference crystal system. Contributions describe the fitted model
              and cannot establish cause.
            </small>
          </details>
        </section>
        <section className="sp-panel">
          <h3>Test error</h3>
          <p>Lower Brier scores mean less squared probability error.</p>
          <StudyTable name="Test metrics">
            <table>
              <thead>
                <tr>
                  <th>Ranking</th>
                  <th>Brier</th>
                  <th>Log loss</th>
                </tr>
              </thead>
              <tbody>
                {(['constant', 'spaceGroup', 'model'] as const).map((k, i) => (
                  <tr key={k}>
                    <td>{['Constant', 'Space group', 'Model'][i]}</td>
                    <td>{metrics[k].brier.toFixed(4)}</td>
                    <td>{metrics[k].logLoss.toFixed(4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </StudyTable>
          <p>
            Brier improvement over the space-group baseline is{' '}
            {delta.toFixed(4)}. The 95% interval is {lo.toFixed(4)} to{' '}
            {hi.toFixed(4)} across 2,000 bootstrap samples of whole test
            systems.
          </p>
        </section>
      </div>
      <section className="sp-panel">
        <h3>Predicted and observed conflict rates</h3>
        <p>
          Ten groups ordered from highest to lowest score. Every test
          composition contributes once.
        </p>
        <StudyTable name="Conflict calibration">
          <table>
            <thead>
              <tr>
                <th>Group</th>
                <th>Compositions</th>
                <th>Predicted</th>
                <th>Observed</th>
                <th>Conflicts</th>
              </tr>
            </thead>
            <tbody>
              {data.deciles.map((d, i) => (
                <tr key={i}>
                  <td>{i + 1}</td>
                  <td>{d.n}</td>
                  <td>{pct(d.mean, 1)}</td>
                  <td>{pct(d.positive / d.n, 1)}</td>
                  <td>{d.positive}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </StudyTable>
        <p>
          Logistic regression used {fmt(data.splits.train.n)} training
          compositions. Validation on {fmt(data.splits.validation.n)}{' '}
          compositions selected an L2 penalty of {data.penalty}. The{' '}
          {fmt(data.splits.test.systems)} test element sets appear in neither
          fitting nor validation.
        </p>
        <p className="sp-warning">
          This study uses the fixed near-direct screen at 50 meV/atom. It
          estimates disagreement within the recorded PBE calculations. Unknown
          alternative coverage, experimental results and device yield are
          outside its scope.
        </p>
        <p className="sp-note">{credit}</p>
      </section>
    </>
  )
}
