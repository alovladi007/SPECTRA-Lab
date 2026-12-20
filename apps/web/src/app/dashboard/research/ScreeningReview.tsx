import React, { useMemo, useState } from 'react'
import { Export, fmt, pct, Range, save, Stat } from './common'
import { StudyTable, useStudyWidth } from './StudyViewport'
import {
  pairedList,
  ranking,
  type Ranking,
  type ScreeningData,
} from './screening'

const methodName = (s: string) =>
  s.replace('lora', 'LoRA').replace('ngram', 'character n-grams')
const pageSize = 8
const hitCount = (value: number) => value + (value === 1 ? ' hit' : ' hits')

function RecoveryChart({
  a,
  b,
  budget,
}: {
  a: Ranking
  b: Ranking
  budget: number
}) {
  const { ref, width } = useStudyWidth(720)
  const total = a.order.length,
    positives = a.hits[total]
  const x = (n: number) => 35 + (n / total) * (width - 56),
    y = (n: number) => 174 - (154 * n) / positives
  return (
    <>
      <svg
        ref={ref}
        className="sp-chart sp-study-plot"
        viewBox={`0 0 ${width} 220`}
        role="img"
        aria-label={`Calculated positives found by number reviewed. At ${budget} rows, A finds ${a.hits[budget]} and B finds ${b.hits[budget]} of ${positives}.`}
      >
        {[0, 0.25, 0.5, 0.75, 1].map((t) => (
          <g key={t}>
            <line
              x1={x(0)}
              x2={x(total)}
              y1={y(t * positives)}
              y2={y(t * positives)}
              stroke="#dce5eb"
            />
            <text x={x(0) - 5} y={y(t * positives) + 4} textAnchor="end">
              {Math.round(t * positives)}
            </text>
            {(width > 340 || t * 2 === Math.floor(t * 2)) && (
              <text x={x(t * total)} y={192} textAnchor="middle">
                {Math.round(t * total)}
              </text>
            )}
          </g>
        ))}
        <line
          x1={x(0)}
          x2={x(total)}
          y1={y(0)}
          y2={y(positives)}
          stroke="#8898a6"
          strokeDasharray="2 4"
        />
        <line
          x1={x(budget)}
          y1={y(0)}
          x2={x(budget)}
          y2={y(positives)}
          stroke="#465568"
        />
        {[a, b].map((r, i) => (
          <g key={i} stroke={i ? '#788aaa' : '#006d65'}>
            <polyline
              points={r.curve.map(([n, v]) => x(n) + ',' + y(v)).join(' ')}
              strokeWidth="2"
              strokeDasharray={i ? '6 3' : undefined}
              fill="none"
            />
            <circle
              cx={x(budget)}
              cy={y(r.hits[budget])}
              r={i ? 3 : 5}
              strokeWidth={2}
              fill="#fff"
            />
          </g>
        ))}
        <text x={x(total / 2)} y={214} textAnchor="middle">
          Records reviewed
        </text>
      </svg>
      <div className="sp-legend">
        <span>A · {methodName(a.method)}</span>
        <span>B · {methodName(b.method)}</span>
      </div>
    </>
  )
}

export function ScreeningReview({
  data,
  load,
}: {
  data: ScreeningData
  load: (formula: string, sg: number) => void
}) {
  const [left, pickLeft] = useState(0),
    [right, pickRight] = useState(1)
  const [budget, setBudget] = useState(204),
    [view, setView] = useState('Changed')
  const [query, setQuery] = useState(''),
    [page, setPage] = useState(0)
  const [positive, setPositive] = useState(false)
  const a = useMemo(() => ranking(data, left), [data, left])
  const b = useMemo(() => ranking(data, right), [data, right])
  const result = useMemo(
    () => pairedList(data, a, b, budget),
    [data, a, b, budget],
  )
  const {
    first,
    second,
    overlap,
    sharedHits,
    onlyAHits,
    onlyBHits,
    difference,
    list,
  } = result
  const needle = query.trim().toLowerCase()
  const rows = list
    .filter(
      (r) =>
        (view === 'All' ||
          view === r.selection ||
          (view === 'Changed' &&
            (r.selection === 'A only' || r.selection === 'B only'))) &&
        (!positive || r.target === 1) &&
        (!needle ||
          [r.id, r.formula, r.composition, r.system].some((s) =>
            s.toLowerCase().includes(needle),
          )),
    )
    .sort(
      (p, q) =>
        Math.min(p.rankA, p.rankB) - Math.min(q.rankA, q.rankB) ||
        p.position - q.position,
    )
  const start = page * pageSize
  const total = a.order.length,
    hits = a.hits[total]
  const changeBudget = (n: number) => {
    setPage(0)
    setBudget(n)
  }
  function download() {
    const { methods, test_sha256, projection } = data
    save(
      'SPECTRA-screening.json',
      JSON.stringify(
        {
          source: {
            methods,
            test_sha256,
            projection,
            shard: 0,
            ordinalConvention:
              'Zero-based record within shard 0. Position is one-based test CSV order.',
          },
          task: 'Calculated Alexandria PBE gap >= 0.5 eV. Higher scores rank first. Ties use the archived test order.',
          sensitivity:
            'Fewest and most allow all orderings within the boundary score. Mean uses uniform selection there.',
          view: {
            selection: view,
            positiveOnly: positive,
            query,
            matchingIds: rows.map((r) => r.id),
          },
          ...result,
        },
        null,
        2,
      ),
      'application/json',
    )
  }
  function picker(
    label: string,
    value: number,
    other: number,
    change: (i: number) => void,
  ) {
    return (
      <label>
        {label}
        <select
          value={value}
          onChange={(e) => {
            change(+e.target.value)
            setPage(0)
          }}
        >
          {data.methods.map((method, i) => (
            <option key={method} value={i} disabled={i === other}>
              {methodName(method)}
            </option>
          ))}
        </select>
      </label>
    )
  }
  return (
    <section className="sp-panel">
      <div className="sp-heading">
        <div>
          <h3>Compare screening lists</h3>
          <p>
            Rank the same {fmt(total)} held-out calculations. A hit is a PBE gap
            of at least 0.5 eV. The archive contains {hits} hits in this test
            set.
          </p>
        </div>
        <Export label="Export screening comparison" action={download} />
      </div>
      <div className="sp-fields">
        {picker('Ranking A', left, right, pickLeft)}
        {picker('Ranking B', right, left, pickRight)}
        <button
          type="button"
          className="sp-link"
          onClick={() => {
            pickLeft(right)
            pickRight(left)
            setPage(0)
          }}
        >
          Swap rankings
        </button>
      </div>
      <div className="sp-layout">
        <div>
          <Range
            label="Screening budget"
            min={1}
            max={total}
            value={budget}
            change={changeBudget}
            unit="records"
          />
          <div className="sp-segment">
            {[20, 100, 204, 512, total].map((n) => (
              <button
                key={n}
                type="button"
                aria-pressed={budget === n}
                onClick={() => changeBudget(n)}
              >
                {n === total ? 'All records' : fmt(n)}
              </button>
            ))}
          </div>
          <p className="sp-note">
            Cumulative hits · the dotted line shows the expectation for random
            selection.
          </p>
          <RecoveryChart a={a} b={b} budget={budget} />
        </div>
        <div>
          <div className="sp-stats">
            <Stat
              label="Hits in A"
              value={String(first.hits)}
              detail={pct(first.precision, 1) + ' precision'}
            />
            <Stat
              label="Hits in B"
              value={String(second.hits)}
              detail={pct(second.precision, 1) + ' precision'}
            />
            <Stat
              label="Shared records"
              value={fmt(overlap)}
              detail={hitCount(sharedHits)}
            />
          </div>
          <p aria-live="polite">
            A finds {hitCount(onlyAHits)} that B misses. B finds{' '}
            {hitCount(onlyBHits)} that A misses.{' '}
            {difference === 0
              ? 'The hit counts are equal.'
              : (difference > 0 ? 'A' : 'B') +
                ' finds ' +
                Math.abs(difference) +
                ' more overall.'}
          </p>
          <h4>What if tied scores changed order?</h4>
          {[first, second].map((r, i) => (
            <p key={i}>
              <b>{i ? 'B' : 'A'}</b> ·{' '}
              {r.slots === r.group ? (
                'All records at the cutoff fit.'
              ) : (
                <>
                  The budget admits {r.slots} of {r.group} tied records.{' '}
                  {r.fewest === r.most
                    ? `All orders give ${hitCount(r.fewest)}.`
                    : `The list could contain ${r.fewest} to ${r.most} hits, averaging ${r.mean.toFixed(1)} under random tie breaking.`}
                </>
              )}
            </p>
          ))}
          <p className="sp-note">
            The chart uses original test order to break ties. The ranges cover
            ties at one cutoff only. Raw model scores have different scales.
            These results use archived predictions, and CPU replays can change
            ranks.
          </p>
        </div>
      </div>
      <div className="sp-fields">
        <label>
          Show records
          <select
            value={view}
            onChange={(e) => {
              setPage(0)
              setView(e.target.value)
            }}
          >
            {['Changed', 'A only', 'B only', 'Both', 'Neither', 'All'].map(
              (name) => (
                <option value={name} key={name}>
                  {name === 'Changed' ? 'In one list only' : name}
                </option>
              ),
            )}
          </select>
        </label>
        <label>
          Find a material
          <input
            type="search"
            value={query}
            placeholder="ID, formula or element set"
            onChange={(e) => {
              setQuery(e.target.value)
              setPage(0)
            }}
          />
        </label>
        <label>
          <input
            type="checkbox"
            checked={positive}
            onChange={(e) => {
              setPositive(e.target.checked)
              setPage(0)
            }}
          />{' '}
          Only gaps ≥ 0.5 eV
        </label>
      </div>
      {rows.length > 0 ? (
        <>
          <StudyTable name="Screening records">
            <table>
              <thead>
                <tr>
                  {[
                    'Formula',
                    'Space group',
                    'PBE gap (eV)',
                    'A rank',
                    'B rank',
                    'Selected by',
                    'Alexandria ID',
                  ].map((h) => (
                    <th key={h}>{h}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {rows.slice(start, start + pageSize).map((r) => (
                  <tr key={r.id}>
                    <td>
                      <button
                        type="button"
                        className="sp-link"
                        aria-label={'Load screening record ' + r.id}
                        onClick={() => load(r.composition, r.sg)}
                      >
                        {r.formula}
                      </button>
                    </td>
                    <td>{r.sg}</td>
                    <td>{r.gap}</td>
                    <td>{fmt(r.rankA)}</td>
                    <td>{fmt(r.rankB)}</td>
                    <td>{r.selection}</td>
                    <td>{r.id}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </StudyTable>
          <div className="sp-segment">
            <button disabled={page === 0} onClick={() => setPage(page - 1)}>
              Previous records
            </button>
            <span className="sp-readout">
              {fmt(start + 1)}–{fmt(Math.min(start + pageSize, rows.length))} of{' '}
              {fmt(rows.length)}
            </span>
            <button
              disabled={start + pageSize >= rows.length}
              onClick={() => setPage(page + 1)}
            >
              Next records
            </button>
          </div>
        </>
      ) : (
        <p role="status">No records match these filters.</p>
      )}
      <p className="sp-note">
        Select a formula to load its reduced composition and space group into
        Virtual candidate above. Filters affect the table only. The export
        includes every rank, original score, source ID and matching row ID.
      </p>
    </section>
  )
}
