import React, { useState, useMemo, useDeferredValue } from 'react'
import { Reference, save, Export, fmt } from './common'
import { index, Publications, Latent, Work } from './searchTitles'
import { TopicBench, type TopicResults } from './TopicBench'
import { TitleLab } from './TitleLab'
import type { TitleRouter } from './titleRouter'
const examples = [
  ['EUV lithography', 'roughness'],
  ['silicon carbide', 'MOSFET'],
  ['wafer', 'defect'],
  ['thin films', 'ellipsometry'],
]
const link = (row: Work) =>
  'https://doi.org/' + row[0].split('/').map(encodeURIComponent).join('/')
export function Literature({
  data,
  model,
  topics,
  router,
}: {
  data: Publications
  model: Latent
  topics: TopicResults
  router: TitleRouter
}) {
  const [mode, view] = useState(0)
  const [title, edit] = useState(
    'Line edge roughness in extreme ultraviolet lithography',
  )
  const [a, first] = useState(examples[0][0]),
    [b, second] = useState(examples[0][1]),
    [area, change] = useState(''),
    [since, limit] = useState(1990),
    [all, how] = useState(true),
    [order, sort] = useState('fit'),
    [n, more] = useState(10)
  const [shelf, store] = useState<Work[]>([])
  const db = useMemo(() => index(data, model), [data, model])
  const left = useDeferredValue(a),
    right = useDeferredValue(b)
  const matches = useMemo(
    () => db.search(left, right, area, since, all, order),
    [db, left, right, area, since, all, order],
  )
  const pending = left !== a || right !== b
  const source =
    'Crossref bibliographic metadata. SPECTRA sample of 72 title searches, 1990–2026. Verify the original papers before citing. No full text.'
  function download(rows: Work[]) {
    save(
      'SPECTRA-library.json',
      JSON.stringify(
        {
          source,
          sha256: model.publication_sha256,
          fields: [
            'doi',
            'title',
            'year',
            'venue',
            'crossrefCitedBy',
            'searchSections',
          ],
          records: rows,
        },
        null,
        2,
      ),
    )
  }
  return (
    <>
      <div className="sp-heading">
        <div>
          <h2>Research literature</h2>
          <p>
            {fmt(data.records.length)} article and conference titles ·{' '}
            {data.sections.length} research areas · Crossref metadata
          </p>
        </div>
        <Export
          label={'Export reading list (' + shelf.length + ')'}
          action={() => download(shelf)}
        />
      </div>
      <div className="sp-segment" role="group" aria-label="Literature tools">
        {['Search papers', 'Classify a title', 'Review predictions'].map(
          (v, i) => (
            <button key={v} aria-pressed={mode === i} onClick={() => view(i)}>
              {v}
            </button>
          ),
        )}
      </div>
      {mode === 1 && (
        <TitleLab
          title={title}
          edit={edit}
          model={router}
          explore={(field, words) => {
            first(words.slice(0, 120))
            second('')
            change(field)
            limit(1990)
            how(false)
            sort('fit')
            more(10)
            view(0)
          }}
        />
      )}
      {mode === 2 && (
        <TopicBench
          report={topics}
          catalog={data}
          inspect={(row) => {
            edit(row[1])
            view(1)
          }}
          shelf={shelf}
          toggle={(row) =>
            store((prev) =>
              prev.some((r) => r[0] === row[0])
                ? prev.filter((r) => r[0] !== row[0])
                : [...prev, row],
            )
          }
        />
      )}
      {mode === 0 && (
        <>
          <section className="sp-panel">
            <h3>Find papers connecting two topics</h3>
            <div className="sp-fields">
              <label>
                First topic or DOI
                <input
                  type="search"
                  value={a}
                  maxLength={120}
                  onChange={(e) => {
                    first(e.target.value)
                    more(10)
                  }}
                />
              </label>
              <label>
                Second topic · optional
                <input
                  type="search"
                  value={b}
                  maxLength={120}
                  onChange={(e) => {
                    second(e.target.value)
                    more(10)
                  }}
                />
              </label>
              <label>
                Research area
                <select
                  value={area}
                  onChange={(e) => {
                    change(e.target.value)
                    more(10)
                  }}
                >
                  <option value="">All areas</option>
                  {data.sections.map((v) => (
                    <option key={v}>{v}</option>
                  ))}
                </select>
              </label>
              <label>
                Published since
                <select
                  value={since}
                  onChange={(e) => {
                    limit(+e.target.value)
                    more(10)
                  }}
                >
                  {Array.from({ length: 37 }, (_, i) => (
                    <option key={i}>{1990 + i}</option>
                  ))}
                </select>
              </label>
            </div>
            <div className="sp-row">
              <div className="sp-segment">
                {examples.map(([x, y]) => (
                  <button
                    key={x}
                    onClick={() => {
                      first(x)
                      second(y)
                      limit(1990)
                      change('')
                      more(10)
                    }}
                  >
                    {x} + {y}
                  </button>
                ))}
              </div>
              <button
                className="sp-link"
                onClick={() => {
                  first('')
                  second('')
                  limit(1990)
                  change('')
                  more(10)
                }}
              >
                Clear filters
              </button>
            </div>
            <details>
              <summary>What counts as evidence?</summary>
              <p>
                This index searches titles only. It combines term frequency and
                rarity (BM25) with cosine similarity in a 64-dimensional topic
                model fitted to these titles. Each nonempty box needs a lexical
                match. Two-box searches use the harmonic mean of their scores.
                Remove the second topic to look up a DOI.
              </p>
              <p>
                Coverage depends on the 72 source queries. Publication dates and
                citation counts are deposited metadata. A match does not confirm
                a claim or rule out a retraction. Open a DOI to check the
                article. Saved papers stay in memory until you leave this view.
                Export the list to keep it.
              </p>
            </details>
          </section>
          <div className="sp-layout">
            <section className="sp-panel" aria-busy={pending}>
              <div className="sp-row">
                <h3>
                  {pending
                    ? 'Searching…'
                    : fmt(matches.length) + ' matching titles'}
                </h3>
                <div className="sp-segment">
                  {['fit', 'recent', 'cited'].map((key, i) => (
                    <button
                      key={key}
                      aria-pressed={key === order}
                      onClick={() => sort(key)}
                    >
                      {['Relevance', 'Newest', 'Citations'][i]}
                    </button>
                  ))}
                </div>
              </div>
              {!matches.length && (
                <p>
                  No titles matched these filters. Try fewer words, an
                  alternative spelling or a broader date range.
                </p>
              )}
              {matches.slice(0, n).map(({ row }) => {
                const saved = shelf.some((r) => r[0] === row[0])
                return (
                  <article className="sp-paper" key={row[0]}>
                    <small>
                      {row[2]} · {row[3]}
                    </small>
                    <div>
                      <Reference href={link(row)}>{row[1]}</Reference>
                    </div>
                    <div className="sp-row">
                      <small>
                        {row[0]} · Cited by {fmt(row[4])}
                      </small>
                      <button
                        className="sp-link"
                        onClick={() =>
                          store(
                            saved
                              ? shelf.filter((r) => r[0] !== row[0])
                              : [...shelf, row],
                          )
                        }
                      >
                        {saved ? 'Remove from list' : '+ Save paper'}
                      </button>
                    </div>
                  </article>
                )
              })}
              {matches.length > n && (
                <button className="sp-link" onClick={() => more(n + 20)}>
                  Show more titles
                </button>
              )}
            </section>
            <aside className="sp-panel sp-tools">
              <h3>Search options</h3>
              <label>
                Within each topic
                <select
                  value={all ? 'all' : 'any'}
                  onChange={(e) => how(e.target.value === 'all')}
                >
                  <option value="all">Require all terms</option>
                  <option value="any">Require any term</option>
                </select>
              </label>
              <p>Terms after filtering</p>
              <div className="sp-readout">
                {[db.tokens(left).join(' · '), db.tokens(right).join(' · ')]
                  .filter(Boolean)
                  .join(' + ') || 'All titles'}
              </div>
              {!!matches.length && (
                <Export
                  label={'Export first ' + Math.min(100, matches.length)}
                  action={() =>
                    download(matches.slice(0, 100).map((v) => v.row))
                  }
                />
              )}
              <h3>Reading list</h3>
              {shelf.length ? (
                shelf.map((work) => (
                  <article className="sp-paper" key={work[0]}>
                    <Reference href={link(work)}>{work[1]}</Reference>
                    <br />
                    <button
                      className="sp-link"
                      onClick={() =>
                        store(shelf.filter((r) => r[0] !== work[0]))
                      }
                    >
                      Remove
                    </button>
                  </article>
                ))
              ) : (
                <p>Save a paper to collect references for review.</p>
              )}
              <small>
                <Reference href="https://www.crossref.org/documentation/retrieve-metadata/rest-api/">
                  Crossref
                </Reference>{' '}
                · Search runs on this device. DOI links open externally.
              </small>
            </aside>
          </div>
        </>
      )}
    </>
  )
}
