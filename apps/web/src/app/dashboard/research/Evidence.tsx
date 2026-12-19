import React, { useState } from 'react'
import { Export, save } from './common'
export type Card = {
  id: string
  area: string
  title: string
  terms: string
  answer: string
  limit: string
  next: string
  sources: Record<string, string>
}
export function Evidence({
  cards,
  open,
}: {
  cards: Card[]
  open: (s: string) => void
}) {
  const [q, query] = useState(''),
    [saved, select] = useState<string[]>([])
  const stop = new Set(
    'how what could do can a and the at on is as for which that this across from when are to your my about between or no of i we did has have an does there were would any give me in please you into both by use many'.split(
      ' ',
    ),
  )
  const tokens = (s: string) =>
    Array.from(new Set(s.toLowerCase().match(/[a-z0-9]+/g) ?? [])).filter(
      (t) => !stop.has(t),
    )
  const words = tokens(q)
  const rank = cards
    .map((r) => {
      const searchable = tokens(r.terms + ' ' + r.title + ' ' + r.area),
        more = tokens(r.answer)
      return {
        r,
        score: words.reduce(
          (s, t) => s + (searchable.includes(t) ? 3 : more.includes(t) ? 1 : 0),
          0,
        ),
      }
    })
    .filter((h) => h.score || !q.trim())
    .sort((a, b) => b.score - a.score)
  return (
    <>
      <div className="sp-heading">
        <div>
          <h2>Research evidence</h2>
          <p>
            Search the computed results, inspect limits and assemble a review
            packet.
          </p>
        </div>
        {saved.length > 0 && (
          <Export
            label={'Export evidence (' + saved.length + ')'}
            action={() =>
              save(
                'SPECTRA-evidence.json',
                JSON.stringify(
                  {
                    purpose:
                      'Research review only. Numerical sources in services/analysis/app/research/atlas. See research/README.md for attribution.',
                    records: cards.filter((r) => saved.includes(r.id)),
                  },
                  null,
                  2,
                ),
              )
            }
          />
        )}
      </div>
      <section className="sp-panel">
        <label>
          Search findings
          <input
            type="search"
            maxLength={220}
            value={q}
            onChange={(e) => query(e.target.value)}
            placeholder="Try GMIN leakage or vibration stability"
          />
        </label>
        <div className="sp-row">
          {['GMIN', 'NaSiTe4Y', 'Qwen', 'JARVIS', 'film', 'diode', ''].map(
            (k) => (
              <button className="sp-link" key={k} onClick={() => query(k)}>
                {k || 'Show all'}
              </button>
            ),
          )}
        </div>
        <p className="sp-note">
          Local keyword ranking over {cards.length} evidence records. Each
          answer is assembled from versioned data. The optional Qwen selector
          runs separately on a local computer.
        </p>
      </section>
      {rank.length ? (
        rank.map(({ r }) => {
          const savedNow = saved.includes(r.id)
          return (
            <section className="sp-panel" key={r.id}>
              <div className="sp-row">
                <h3>{r.title}</h3>
                <button
                  className="sp-link"
                  onClick={() =>
                    select(
                      savedNow
                        ? saved.filter((v) => v !== r.id)
                        : [...saved, r.id],
                    )
                  }
                >
                  {savedNow ? 'Remove evidence' : '+ Save evidence'}
                </button>
              </div>
              <p>{r.answer}</p>
              <p className="sp-warning">{r.limit}</p>
              <p>{r.next}</p>
              <div className="sp-row">
                <button className="sp-action" onClick={() => open(r.area)}>
                  Open {r.area} →
                </button>
                <details>
                  <summary>Source hashes</summary>
                  {Object.entries(r.sources).map(([k, h]) => (
                    <p key={k} style={{ overflowWrap: 'anywhere' }}>
                      {k}.json · SHA-256 {h}
                    </p>
                  ))}
                </details>
              </div>
            </section>
          )
        })
      ) : (
        <section className="sp-panel">
          <h3>No matching evidence</h3>
          <p>Search the title index to find related publications.</p>
          <button className="sp-link" onClick={() => open('Literature')}>
            Open Literature →
          </button>
        </section>
      )}
    </>
  )
}
