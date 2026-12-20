import React, { useState } from 'react'
import { Export, fmt, pct, Reference, save } from './common'
import type { Publications, Work } from './searchTitles'
type Quality = {
  n: number
  accuracy: number
  correct: number
  macro_f1: number
  top3: number
  confusion: number[][]
}
export interface TopicResults {
  publication_sha256: string
  revision: string
  weights_sha256: string
  hashes: Record<string, string>
  fields: string[]
  train: number
  validation: number
  test: number
  parameters: number
  trainable: number
  selected_epoch: number
  history: Quality[]
  accuracy_gain_interval: number[]
  adapter: Quality
  linear: Quality
  decisions: [number, number, number, number[], number[]][]
}
export function TopicBench({
  report,
  catalog,
  inspect,
  shelf,
  toggle,
}: {
  report: TopicResults
  catalog: Publications
  inspect: (paper: Work) => void
  shelf: Work[]
  toggle: (paper: Work) => void
}) {
  const [area, filter] = useState(-1),
    [status, decide] = useState('all'),
    [page, show] = useState(0)
  const q = report.adapter,
    b = report.linear
  const rows = report.decisions.filter(
    ([, target, control, pred]) =>
      (area === -1 || target === area) &&
      (status === 'all' ||
        (status === 'wrong' && target !== pred[0]) ||
        (status === 'split' && control !== pred[0]) ||
        (status === 'missed' && !pred.includes(target))),
  )
  const fields = report.fields
  const span = report.accuracy_gain_interval
    .map((x) => (x * 100).toFixed(1))
    .join(' to ')
  const saveCases = () =>
    save(
      'SPECTRA-title-decisions.json',
      JSON.stringify(
        {
          filters: { area: fields[area] ?? 'all', status },
          publicationSha256: report.publication_sha256,
          baseRevision: report.revision,
          weightsSha256: report.weights_sha256,
          adapterFiles: report.hashes,
          source:
            'Crossref query category. Three largest restricted scores rounded to six decimals.',
          rows: rows.map(([i, t, c, order, scores]) => ({
            doi: catalog.records[i][0],
            title: catalog.records[i][1],
            year: catalog.records[i][2],
            retrievedBy: fields[t],
            control: fields[c],
            ranked: order.map((j, k) => ({
              field: fields[j],
              score: scores[k],
            })),
          })),
        },
        null,
        2,
      ),
    )
  return (
    <section className="sp-panel">
      <div className="sp-heading">
        <div>
          <h3>Title routing · 12 research areas</h3>
          <p>
            How often did a model recover the search category that returned a
            paper?
          </p>
        </div>
        <Export label="Export title decisions" action={saveCases} />
      </div>
      <div className="sp-scroll">
        <table>
          <thead>
            <tr>
              <th>Method</th>
              <th>Correct</th>
              <th>Accuracy</th>
              <th>Macro F1</th>
              <th>In first three</th>
            </tr>
          </thead>
          <tbody>
            {[q, b].map((m, i) => (
              <tr key={i}>
                <td>
                  {i
                    ? 'Character TF-IDF + logistic regression'
                    : 'Qwen2.5 1.5B + LoRA'}
                </td>
                <td>
                  {m.correct} / {m.n}
                </td>
                <td>{pct(m.accuracy, 1)}</td>
                <td>{m.macro_f1.toFixed(3)}</td>
                <td>{pct(m.top3, 1)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p>
        Paired accuracy difference, adapter minus control ·{' '}
        {((q.accuracy - b.accuracy) * 100).toFixed(1)} percentage points. A
        category-stratified bootstrap gave a 95% interval of {span} points.
      </p>
      <p className="sp-note">
        The labels come from retrieval queries. Multiple categories can
        plausibly apply. These are stored test decisions. Use “Analyze full
        title” to compare a separate local classifier.
      </p>
      <details>
        <summary>Training split and confusion matrix</summary>
        <p>
          {fmt(report.train)} training titles through 2020 · {report.validation}{' '}
          validation titles in 2021–22 · {report.test} test titles in 2023–26.
          Each split is balanced by search category. Titles with repeated
          normalized forms or more than one label were excluded. Each method
          sees the same title prefix, capped at 22 Qwen tokens.
        </p>
        <p>
          {fmt(report.trainable)} trainable parameters. Epoch{' '}
          {report.selected_epoch} selected by validation macro F1 from{' '}
          {report.history.length} epochs. Rows give the retrieval label. Columns
          give the adapter’s first choice.
        </p>
        <div className="sp-scroll">
          <table>
            <thead>
              <tr>
                <th>Area</th>
                {fields.map((s, i) => (
                  <th key={s} title={s}>
                    {i + 1}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {q.confusion.map((line, i) => (
                <tr key={i}>
                  <td>
                    {i + 1}. {fields[i]}
                  </td>
                  {line.map((x, j) => (
                    <td
                      key={j}
                      style={{
                        background:
                          i === j
                            ? '#d7f3ee'
                            : x > 2
                              ? '#fff0d8'
                              : 'transparent',
                      }}
                    >
                      {x || '·'}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
      <div className="sp-fields">
        <label>
          Retrieval category
          <select
            value={area}
            onChange={(e) => {
              show(0)
              filter(Number(e.target.value))
            }}
          >
            <option value="-1">All areas</option>
            {fields.map((v, i) => (
              <option key={v} value={i}>
                {v}
              </option>
            ))}
          </select>
        </label>
        <label>
          Review decisions
          <select
            value={status}
            onChange={(e) => {
              show(0)
              decide(e.target.value)
            }}
          >
            <option value="all">All test titles</option>
            <option value="split">Methods disagree</option>
            <option value="wrong">Adapter first choice differs</option>
            <option value="missed">Label outside first three</option>
          </select>
        </label>
      </div>
      <div className="sp-heading">
        <p>
          {rows.length} titles · page {page + 1} of{' '}
          {Math.max(1, Math.ceil(rows.length / 4))}
        </p>
        <div className="sp-segment">
          <button disabled={!page} onClick={() => show(page - 1)}>
            Previous titles
          </button>
          <button
            disabled={(page + 1) * 4 >= rows.length}
            onClick={() => show(page + 1)}
          >
            Next titles
          </button>
        </div>
      </div>
      {rows.slice(page * 4, page * 4 + 4).map(([i, t, c, order, scores]) => {
        const [doi, title, year] = catalog.records[i]
        return (
          <article className="sp-paper" key={doi}>
            <Reference
              href={
                'https://doi.org/' +
                doi.split('/').map(encodeURIComponent).join('/')
              }
            >
              {title}
            </Reference>
            <p>
              {year} · Indexed under {fields[t]} · Linear control chose{' '}
              {fields[c]}
            </p>
            <small>
              {order
                .map((j, k) => fields[j] + ' ' + pct(scores[k], 1))
                .join(' · ')}
            </small>
            <div className="sp-row">
              <button
                className="sp-link"
                onClick={() => inspect(catalog.records[i])}
              >
                Analyze full title
              </button>
              <button
                className="sp-link"
                onClick={() => toggle(catalog.records[i])}
              >
                {shelf.some((row) => row[0] === doi)
                  ? 'Remove from list'
                  : '+ Save paper'}
              </button>
            </div>
          </article>
        )
      })}
      <p className="sp-note">
        Percentages above are normalized scores over 12 answer tokens. Read the
        original article before using a suggested category as evidence.
      </p>
    </section>
  )
}
