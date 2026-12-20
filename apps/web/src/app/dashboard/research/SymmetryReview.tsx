import React, { useMemo, useState } from 'react'
import {
  parseGroups,
  symmetryRanker,
  type Ensemble,
  type Symmetry,
  type SymmetryCase,
} from './crystal'
import { Export, Stat, save, fmt, pct } from './common'

function summarize([formula, options]: SymmetryCase) {
  const head = options.reduce((a, b) => (a[4] >= b[4] ? a : b))
  const base = options.reduce((a, b) => (a[3] >= b[3] ? a : b))
  const delta = head[1] / head[2] - base[1] / base[2]
  return {
    formula,
    options,
    delta,
    disagree: head[0] !== base[0],
    mixed: options.some(([, n, total]) => n > 0 && n < total),
  }
}

export function SymmetryReview({
  net,
  model,
  formula,
  sg,
  load,
}: {
  net: Ensemble
  model: Symmetry
  formula: string
  sg: number
  load: (formula: string, sg: number) => void
}) {
  const rank = useMemo(() => symmetryRanker(net, model), [net, model])
  const [others, setOthers] = useState('216, 225'),
    [mode, view] = useState(false)
  const [filter, choose] = useState('different'),
    [query, search] = useState(''),
    [page, setPage] = useState(0)
  const cases = useMemo(() => model.cases.map(summarize), [model])
  const matches = useMemo(
    () =>
      cases.filter(
        (row) =>
          row.formula.toLowerCase().includes(query.trim().toLowerCase()) &&
          (filter === 'all' ||
            (filter === 'different' && row.disagree) ||
            (filter === 'plus' && row.delta > 0) ||
            (filter === 'minus' && row.delta < 0) ||
            (filter === 'mixed' && row.mixed)),
      ),
    [cases, query, filter],
  )
  const current = mode ? matches[page] : undefined
  const chemical = mode ? current?.formula : formula
  const input = useMemo(
    () =>
      mode
        ? current?.options.map((x) => x[0])
        : parseGroups(String(sg) + ',' + others),
    [mode, current, sg, others],
  )
  const rows = useMemo(
    () => (chemical && input ? rank(chemical, input) : null),
    [chemical, input, rank],
  )
  const test = model.test
  const points = (x: number) => (100 * x).toFixed(2)
  function download() {
    save(
      'SPECTRA-symmetry-ranking.json',
      JSON.stringify(
        {
          identity: model.identity,
          fitSha256: model.archive,
          selectedPenalty: model.penalty,
          formula: chemical,
          target: 'PBE gap >= 0.5 eV and reported hull <= 0.05 eV/atom',
          source: mode
            ? 'Alexandria test formulas with differing fractions'
            : 'User-supplied comparison',
          caution:
            'Relative scores compare groups for the same formula. Refit votes condition on the frozen ensemble. No crystallographic feasibility check.',
          candidates: rows?.map((r) => {
            const observed = current?.options.find((a) => a[0] === r.sg)
            return {
              ...r,
              observed: observed && { pass: observed[1], rows: observed[2] },
            }
          }),
          study: test,
        },
        null,
        2,
      ),
      'application/json',
    )
  }
  return (
    <section className="sp-panel">
      <div className="sp-heading">
        <div>
          <h3>Compare space groups</h3>
          <p>
            Hold the formula fixed and rank alternative symmetries for both
            screening criteria.
          </p>
        </div>
        {rows && <Export label="Export symmetry ranking" action={download} />}
      </div>
      <div className="sp-segment">
        <button aria-pressed={!mode} onClick={() => view(false)}>
          Virtual comparison
        </button>
        <button aria-pressed={mode} onClick={() => view(true)}>
          Held-out cases
        </button>
      </div>
      {mode ? (
        <>
          <div className="sp-fields">
            <label>
              Find test formula
              <input
                type="search"
                value={query}
                maxLength={60}
                onChange={(e) => {
                  search(e.target.value)
                  setPage(0)
                }}
              />
            </label>
            <label>
              Comparison outcome
              <select
                value={filter}
                onChange={(e) => {
                  choose(e.target.value)
                  setPage(0)
                }}
              >
                <option value="all">All informative formulas</option>
                <option value="different">Methods disagree</option>
                <option value="plus">
                  Pairwise choice has higher fraction
                </option>
                <option value="minus">
                  Original choice has higher fraction
                </option>
                <option value="mixed">Mixed labels within a group</option>
              </select>
            </label>
          </div>
          <div className="sp-row">
            <b>
              {current
                ? current.formula +
                  ' · ' +
                  (page + 1) +
                  ' of ' +
                  fmt(matches.length)
                : 'No cases match these filters.'}
            </b>
            <div className="sp-segment">
              <button disabled={!page} onClick={() => setPage(page - 1)}>
                Previous formula
              </button>
              <button
                disabled={page + 1 >= matches.length}
                onClick={() => setPage(page + 1)}
              >
                Next formula
              </button>
            </div>
          </div>
        </>
      ) : (
        <div className="sp-fields">
          <div>
            <small>Virtual candidate above</small>
            <p>
              <b>
                {formula || '—'} · group {sg || '—'}
              </b>
            </p>
          </div>
          <label>
            Alternative groups
            <input
              value={others}
              maxLength={180}
              onChange={(e) => setOthers(e.target.value)}
              placeholder="216, 225"
            />
          </label>
        </div>
      )}
      {rows ? (
        <>
          <div className="sp-scroll">
            <table>
              <thead>
                <tr>
                  <th>Group</th>
                  <th>Pairwise score</th>
                  <th>Original joint score</th>
                  <th>Refits choosing first</th>
                  {mode && <th>Observed passes</th>}
                </tr>
              </thead>
              <tbody>
                {rows.map((r, i) => {
                  const observed = current?.options.find((a) => a[0] === r.sg)
                  return (
                    <tr key={r.sg} data-on={i === 0}>
                      <td>{r.sg}</td>
                      <td>{r.score.toFixed(3)}</td>
                      <td>{pct(r.baseline, 2)}</td>
                      <td>
                        {r.votes} / {model.identity.draws}
                      </td>
                      {observed && (
                        <td>
                          {observed[1]} / {observed[2]}
                        </td>
                      )}
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
          {current && (
            <button
              className="sp-link"
              onClick={() => {
                load(current.formula, rows[0].sg)
                setOthers(
                  rows
                    .slice(1)
                    .map((r) => r.sg)
                    .join(', '),
                )
                view(false)
              }}
            >
              Load comparison into virtual candidate
            </button>
          )}
          <p>
            Higher pairwise scores rank first within this formula. Each refit
            votes for one group. Votes measure sensitivity to the training
            systems sampled, and cannot establish whether a structure exists or
            can be fabricated.
          </p>
        </>
      ) : (
        !mode && (
          <p role="alert">
            Use a supported formula and distinct groups from 1 to 230, separated
            by commas or spaces. Leave the primary group out of the
            alternatives.
          </p>
        )
      )}
      <details>
        <summary>Do rankings improve on the original ensemble?</summary>
        <p>
          Among {fmt(test.multi)} held-out formulas with multiple reported
          groups, {fmt(test.informative)} had different pass fractions. The
          remaining formulas give the same result whichever group is chosen. The
          smaller subset can only be identified after seeing its labels.
        </p>
        <div className="sp-stats">
          <Stat
            label="Higher fraction"
            value={fmt(test.wins)}
            detail="Pairwise choice"
          />
          <Stat
            label="Lower fraction"
            value={fmt(test.losses)}
            detail="Pairwise choice"
          />
          <Stat
            label="Choices differ"
            value={fmt(test.disagree)}
            detail="Including equal outcomes"
          />
        </div>
        <div className="sp-scroll">
          <table>
            <thead>
              <tr>
                <th>Mean pass fraction</th>
                <th>All multi-group formulas</th>
                <th>Different fractions only</th>
              </tr>
            </thead>
            <tbody>
              {(
                [
                  ['Pairwise model', test.linear],
                  ['Original ensemble', test.ensemble],
                  ['Uniform group choice', test.uniform],
                ] as const
              ).map(([name, result]) => (
                <tr key={name}>
                  <td>{name}</td>
                  <td>{pct(result.overall, 3)}</td>
                  <td>{pct(result.conditional, 2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p>
          For the subset with different fractions, the pairwise choice changes
          the mean by {points(test.delta)} percentage points. The paired 95%
          interval is {test.interval.map(points).join(' to ')} points from 4,096
          resamples of whole test systems.
        </p>
        <p>
          Each group’s target is the fraction of its Alexandria records passing
          both the gap and hull cutoffs. Each formula has equal weight. A linear
          ranker uses the frozen networks’ last hidden layers and scores.{' '}
          {fmt(model.train.informative)} training formulas supply{' '}
          {fmt(model.train.pairs)} unequal comparisons. The validation loss
          selected a penalty of {model.penalty}. The {model.identity.draws}{' '}
          training refits keep those networks and that penalty fixed.
        </p>
        <p>
          The test split reuses the existing chemical-system benchmark. No model
          here reads atomic positions. Records with the same formula and
          symmetry can have different outcomes.
        </p>
      </details>
    </section>
  )
}
