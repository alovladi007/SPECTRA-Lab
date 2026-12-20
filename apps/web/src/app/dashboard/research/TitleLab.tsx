import React, { useMemo, useState } from 'react'
import {
  buildRouter,
  retention,
  reviewRule,
  type TitleRouter,
} from './titleRouter'
import { Export, fmt, mean, pct, Range, save, Stat } from './common'

export function TitleLab({
  model,
  title,
  edit,
  explore,
}: {
  model: TitleRouter
  title: string
  edit: (s: string) => void
  explore: (topic: string, words: string) => void
}) {
  const route = useMemo(() => buildRouter(model), [model])
  const [threshold, setThreshold] = useState(85),
    [mask, hide] = useState(false)
  const result = route(title, mask)
  const selected = retention(model, threshold)
  const { test, stress } = model
  const review =
    !result ||
    mask ||
    reviewRule(result.ranked[0].score, result.known.length, threshold)
  const terms =
    result?.contributions
      .slice(0, 4)
      .map((x) => x.word)
      .join(' ') ?? ''
  function download() {
    save(
      'SPECTRA-title-route.json',
      JSON.stringify(
        {
          title,
          model: 'SPECTRA full-title TF-IDF · signed int8',
          sourceSha256: model.source_sha256,
          temperature: model.temperature,
          regularization: model.regularization,
          maskedQueryTerms: mask,
          thresholdPercent: threshold,
          minimumKnownWords: 2,
          review,
          result,
          heldOut: { all: test, unmaskedRetained: selected },
          note: 'Retrieval labels only. Signed contributions split each feature equally among occurrences and sum with the intercept to the top-two logit difference. Masked inputs require review.',
        },
        null,
        2,
      ),
      'application/json',
    )
  }
  return (
    <>
      <div className="sp-layout">
        <section className="sp-panel">
          <div className="sp-heading">
            <h3>Classify a research title</h3>
            {result && (
              <Export label="Export title analysis" action={download} />
            )}
          </div>
          <label>
            Paper title
            <textarea
              rows={3}
              maxLength={600}
              value={title}
              onChange={(e) => edit(e.target.value)}
              placeholder="Enter a semiconductor research title"
            />
          </label>
          <div className="sp-segment">
            <button aria-pressed={!mask} onClick={() => hide(false)}>
              Full title
            </button>
            <button aria-pressed={mask} onClick={() => hide(true)}>
              Hide search vocabulary
            </button>
          </div>
          <p aria-live="polite">
            {!result
              ? 'No matching features. Add descriptive terms or restore the full title.'
              : (review ? 'Review manually' : 'Suggested area') +
                ' · ' +
                result.ranked[0].field +
                ' · ' +
                result.known.length +
                ' distinct words in the vocabulary'}
          </p>
          {result && (
            <>
              {mask && (
                <p>Removed words · {result.removed.join(', ') || 'none'}</p>
              )}
              {result.ranked.slice(0, 3).map(({ field, score }) => (
                <button
                  className="sp-budget"
                  key={field}
                  title={'Find related papers in ' + field}
                  onClick={() => explore(field, terms)}
                >
                  <span>{field}</span>
                  <span className="sp-meter">
                    <span style={{ width: pct(score) }} />
                  </span>
                  <b>{pct(score, 1)}</b>
                </button>
              ))}
              <p>
                Select an area to search the catalog using up to four
                influential words. Scores compare the 12 categories. A high
                score can still be wrong.
              </p>
              <details>
                <summary>Which terms affected the ranking?</summary>
                <p>
                  Positive values favor {result.ranked[0].field} over{' '}
                  {result.ranked[1].field}. Shared character fragments
                  contribute equally per occurrence. All terms plus the
                  intercept sum to the difference in logits.
                </p>
                <div className="sp-scroll">
                  <table>
                    <thead>
                      <tr>
                        <th>Term</th>
                        <th>Evidence</th>
                        <th>Contribution</th>
                      </tr>
                    </thead>
                    <tbody>
                      {result.contributions.map(({ word, margin }) => (
                        <tr key={word}>
                          <td>{word}</td>
                          <td>
                            {result.known.includes(word)
                              ? 'Word and fragments'
                              : 'Fragments only'}
                          </td>
                          <td>{margin.toFixed(3)}</td>
                        </tr>
                      ))}
                      <tr>
                        <td>Intercept</td>
                        <td>Fixed</td>
                        <td>{result.intercept.toFixed(3)}</td>
                      </tr>
                      <tr>
                        <td>Total</td>
                        <td>Top two</td>
                        <td>{result.margin.toFixed(3)}</td>
                      </tr>
                    </tbody>
                  </table>
                </div>
              </details>
            </>
          )}
        </section>
        <aside className="sp-panel sp-tools">
          <h3>Manual review policy</h3>
          <Range
            label="Minimum top score"
            unit="%"
            min={0}
            max={100}
            value={threshold}
            change={setThreshold}
          />
          <p>
            Require two distinct known words and a score at or above the
            threshold. Always review masked titles.
          </p>
          <Stat
            label="Full titles retained"
            value={selected.n + ' / ' + test.n}
            detail={test.n - selected.n + ' sent for review'}
          />
          <Stat
            label="Label agreement among retained"
            value={selected.n ? pct(selected.correct / selected.n, 1) : '—'}
            detail={selected.n - selected.correct + ' differing first choices'}
          />
          <small>
            Exploratory replay of 2023–26 titles. This control does not change
            training. Your title stays on this device.
          </small>
        </aside>
      </div>
      <section className="sp-panel">
        <h3>How much do the original search words matter?</h3>
        <p>
          These labels describe which Crossref query returned a title. A model
          can recover a query from its wording even when the paper spans several
          fields.
        </p>
        <div className="sp-stats">
          <Stat
            label="Full titles"
            value={pct(test.correct / test.n, 1)}
            detail={test.correct + ' / ' + test.n + ' matched'}
          />
          <Stat
            label="Search words removed"
            value={pct(stress.correct / test.n, 1)}
            detail={stress.correct + ' matched · ' + stress.empty + ' unscored'}
          />
          <Stat
            label="Random words removed"
            value={pct(mean(stress.control) / test.n, 1)}
            detail={'Mean over ' + stress.control.length + ' trials'}
          />
        </div>
        <details>
          <summary>Model, splits and masking protocol</summary>
          <p>
            The local classifier reads whole titles. It uses{' '}
            {fmt(model.terms.length)} word and character features from{' '}
            {fmt(model.train)} training titles through 2020. Regularization and
            score temperature were selected on {model.validation.n} titles from
            2021–22. The 8-bit export changed {model.quantized_top1_changes}{' '}
            first choices on the reused test set. The adapter comparison uses
            shorter inputs.
          </p>
          <p>
            Remove the same list of {stress.mask.length} normalized words across
            all categories, then score without retraining. For each control
            draw, keep the same count of words per title at random. Titles
            without usable features count as misses. This test also removes
            important scientific terminology.
          </p>
          <p>{stress.mask.join(' · ')}</p>
        </details>
      </section>
    </>
  )
}
