import React, { useMemo, useState } from 'react'
import { ArrowLeft, ArrowRight, MapPin } from 'lucide-react'
import {
  buildGraph,
  comparisonFormula,
  find,
  kinds,
  trace,
  type Inputs,
  type Kind,
  type Entity,
  type Edge,
} from './evidenceNetwork'
import { Export, fmt, Reference, save } from './common'
import './graph.css'

type Group = Kind | 'All'
type Props = {
  data: Inputs
  full?: boolean
  open: (area: string) => void
  compare: (formula: string) => void
  cell: (id: string) => void
}
const number = 8
function Choose({
  label,
  value,
  onChange,
}: {
  label: string
  value: Group
  onChange: (value: Group) => void
}) {
  return (
    <select
      aria-label={label}
      value={value}
      onChange={(e) => onChange(e.target.value as Group)}
    >
      <option value="All">All types</option>
      {kinds.map((k) => (
        <option key={k}>{k}</option>
      ))}
    </select>
  )
}
function Paging({
  offset,
  change,
  count,
  label,
}: {
  offset: number
  change: (n: number) => void
  count: number
  label: string
}) {
  return (
    <div className="sp-row sp-graph-page">
      <small aria-live="polite">
        {count
          ? fmt(offset + 1) +
            '–' +
            fmt(Math.min(count, offset + number)) +
            ' of ' +
            fmt(count)
          : 'No matches'}
      </small>
      {count > number && (
        <span>
          <button
            aria-label={'Previous ' + label}
            disabled={!offset}
            onClick={() => change(offset - number)}
          >
            <ArrowLeft size={16} />
          </button>
          <button
            aria-label={'Next ' + label}
            disabled={offset + number >= count}
            onClick={() => change(offset + number)}
          >
            <ArrowRight size={16} />
          </button>
        </span>
      )}
    </div>
  )
}
export function KnowledgeGraph({
  data,
  full = false,
  open,
  compare,
  cell,
}: Props) {
  const graph = useMemo(() => buildGraph(data), [data])
  const [term, search] = useState('GaN'),
    [group, filter] = useState<Group>('All')
  const [id, choose] = useState('composition:Ga1N1')
  const [pin, setPin] = useState<string>(),
    [mentions, allow] = useState(false)
  const [related, restrict] = useState<Group>('All')
  const [offset, move] = useState(0),
    [start, scroll] = useState(0)
  const [old, remember] = useState<string[]>([])
  const node = graph.nodes.get(id)!
  const provenance = node.provenance
  const portable = node.composition && data.materials.formulas[node.composition]
  const comparison = comparisonFormula(node, data.materials, full)
  const lookup = (key: string) => graph.nodes.get(key)!
  const results = useMemo(
    () => find(graph, term, group, offset + number),
    [graph, term, group, offset],
  )
  const links = graph.neighbors.get(id)!
  const counts = useMemo(() => {
    const counts = new Map<Kind, number>()
    for (const l of links) {
      const k = graph.nodes.get(l.node)!.kind
      counts.set(k, (counts.get(k) ?? 0) + 1)
    }
    return [...counts].sort((a, b) => b[1] - a[1])
  }, [graph, links])
  const rows = useMemo(
    () =>
      links.filter(
        (l) => related === 'All' || graph.nodes.get(l.node)?.kind === related,
      ),
    [links, graph, related],
  )
  const path = useMemo(
    () => (pin ? trace(graph, pin, id, mentions) : null),
    [graph, pin, id, mentions],
  )
  function visit(next: string, back = false) {
    if (next === id) return
    remember(back ? old.slice(0, -1) : [...old.slice(-39), id])
    choose(next)
    restrict('All')
    scroll(0)
  }
  function packet(edges: Edge[], scope: 'path' | 'neighbors') {
    const keys = new Set([id, ...edges.flatMap((e) => [e.from, e.to])])
    const payload = {
      schema: 'spectra.graph.v1',
      scope,
      selected: id,
      ...(scope === 'path'
        ? { start: pin, allowTitleAndTopicLinks: mentions }
        : { filter: related }),
      nodes: Array.from(keys, lookup),
      edges,
      interpretation:
        'Edges keep their source direction. A connection alone cannot prove identity, experimental validation or patent scope.',
    }
    save(
      'spectra-' + scope + '.json',
      JSON.stringify(payload, null, 2),
      'application/json',
    )
  }
  function title(n: Entity) {
    return (
      <>
        <small>{n.kind}</small>
        <b>{n.name}</b>
      </>
    )
  }
  function relation(e: Edge) {
    return (
      <div className="sp-edge">
        <button onClick={() => visit(e.from)}>{title(lookup(e.from))}</button>
        <span>
          {e.relation} <ArrowRight size={15} />
        </span>
        <button onClick={() => visit(e.to)}>{title(lookup(e.to))}</button>
        <small>{e.basis}</small>
      </div>
    )
  }
  return (
    <section className="sp-graph" aria-label="Evidence connections">
      <div className="sp-heading">
        <div>
          <h2>Knowledge graph</h2>
          <p>
            {fmt(graph.nodes.size)} records · {fmt(graph.edges.length)}{' '}
            documented connections in the portable collection
          </p>
        </div>
        {old.length > 0 && (
          <button
            className="sp-link"
            onClick={() => visit(old[old.length - 1], true)}
          >
            <ArrowLeft size={16} /> Previous record
          </button>
        )}
      </div>
      <div className="sp-graph-columns">
        <section className="sp-panel">
          <h3>Find a record</h3>
          <div className="sp-graph-search">
            <input
              type="search"
              aria-label="Search graph"
              value={term}
              placeholder="Formula, ID, DOI or title"
              onChange={(e) => {
                search(e.target.value)
                move(0)
              }}
            />
            <Choose
              label="Record type"
              value={group}
              onChange={(v) => {
                filter(v)
                move(0)
              }}
            />
          </div>
          <Paging
            offset={offset}
            count={results.total}
            change={move}
            label="records"
          />
          <div className="sp-graph-results">
            {results.ids.slice(offset).map((key) => (
              <button
                key={key}
                aria-pressed={key === id}
                onClick={() => visit(key)}
              >
                {title(lookup(key))}
              </button>
            ))}
          </div>
        </section>
        <div className="sp-graph-detail">
          <section className="sp-panel" aria-label="Selected record">
            <div className="sp-row">
              <span className="sp-kicker">
                {node.kind} · {fmt(links.length)} connections
              </span>
              <button
                className="sp-link"
                onClick={() => setPin(pin === id ? undefined : id)}
              >
                <MapPin size={15} />
                {pin === id ? 'Unpin record' : 'Pin as start'}
              </button>
            </div>
            <h3>{node.name}</h3>
            <p>{node.note}</p>
            {provenance && (
              <details>
                <summary>Calculation provenance</summary>
                <p>
                  {provenance.sourceLabel} · {provenance.record}
                </p>
                <p>
                  {provenance.archiveFile && <>{provenance.archiveFile} · </>}
                  {provenance.ordinal === null
                    ? 'The crosswalk supplies a source ID without a row number.'
                    : 'Row ' + fmt(provenance.ordinal) + ' (zero based)'}
                </p>
                {provenance.shard !== null && (
                  <p>
                    Release manifest SHA-256 ·{' '}
                    <code>{provenance.releaseSHA256}</code>
                  </p>
                )}
                <p>
                  Archive SHA-256 · <code>{provenance.archiveSHA256}</code>
                </p>
                {provenance.cellSHA256 && (
                  <p>
                    Cell SHA-256 · <code>{provenance.cellSHA256}</code>
                  </p>
                )}
              </details>
            )}
            <div
              className="sp-graph-counts"
              role="group"
              aria-label="Connections by type"
            >
              {counts.map(([k, n]) => (
                <button
                  key={k}
                  aria-pressed={related === k}
                  onClick={() => {
                    restrict(related === k ? 'All' : k)
                    scroll(0)
                  }}
                >
                  {k}
                  <b>{fmt(n)}</b>
                  <span>
                    <i style={{ width: (n * 100) / links.length + '%' }} />
                  </span>
                </button>
              ))}
            </div>
            <div className="sp-row sp-graph-actions">
              {node.ref && (
                <Reference href={node.ref}>Original source</Reference>
              )}
              {comparison && (
                <button className="sp-link" onClick={() => compare(comparison)}>
                  Compare {comparison}
                </button>
              )}
              {node.area && (
                <button className="sp-link" onClick={() => open(node.area!)}>
                  Open {node.area}
                </button>
              )}
              {node.cell && (
                <button className="sp-link" onClick={() => cell(node.cell!)}>
                  Inspect cell
                </button>
              )}
            </div>
            {node.formula && !portable && (
              <p className="sp-note">
                {full
                  ? 'Search the mounted archives for this composition. A match is not guaranteed.'
                  : 'This composition is outside the portable search sample. Connect the Alexandria index to compare calculations.'}
              </p>
            )}
          </section>
          {pin && (
            <section className="sp-panel" aria-label="Connection path">
              <div className="sp-row">
                <h3>Trace a connection</h3>
                <button className="sp-link" onClick={() => setPin(undefined)}>
                  Clear start
                </button>
              </div>
              <p>
                From <b>{lookup(pin).name}</b>
              </p>
              <label className="sp-graph-option">
                <input
                  type="checkbox"
                  checked={mentions}
                  onChange={(e) => allow(e.target.checked)}
                />{' '}
                Include title mentions and publication topics
              </label>
              {pin === id ? (
                <p>
                  Choose another record to trace the shortest available path.
                </p>
              ) : path ? (
                <>
                  <div className="sp-row">
                    <b>
                      {path.length} {path.length === 1 ? 'step' : 'steps'}
                    </b>
                    <Export
                      label="Export path"
                      action={() => packet(path, 'path')}
                    />
                  </div>
                  {path.map((e, i) => (
                    <div key={i}>{relation(e)}</div>
                  ))}
                </>
              ) : (
                <p>No connection under the current filter.</p>
              )}
            </section>
          )}
          <section className="sp-panel" aria-label="Linked records">
            <div className="sp-row">
              <h3>Linked records</h3>
              <Choose
                label="Linked type"
                value={related}
                onChange={(v) => {
                  restrict(v)
                  scroll(0)
                }}
              />
              {rows.length > 0 && (
                <Export
                  label="Export connections"
                  action={() =>
                    packet(
                      rows.map((r) => graph.edges[r.edge]),
                      'neighbors',
                    )
                  }
                />
              )}
            </div>
            <Paging
              offset={start}
              count={rows.length}
              change={scroll}
              label="connections"
            />
            {rows.slice(start, start + number).map((l) => {
              const edge = graph.edges[l.edge]
              const reverse = edge.to === id
              return (
                <button
                  key={l.edge}
                  className="sp-graph-neighbor"
                  onClick={() => visit(l.node)}
                >
                  {title(lookup(l.node))}
                  <span>
                    {reverse ? (
                      <ArrowLeft size={15} />
                    ) : (
                      <ArrowRight size={15} />
                    )}
                    {reverse ? 'Incoming' : 'Outgoing'} · {edge.relation}
                  </span>
                  <small>{edge.basis}</small>
                </button>
              )
            })}
          </section>
        </div>
      </div>
      <p className="sp-note">
        Connections can be traversed in either direction. Arrows show the source
        assertion. Formula searches respect element capitalization and reduce
        integer ratios. Title matches use a separate list of literal tokens and
        can be ambiguous. Mined gaps may be extraction errors and patent
        subjects are curated tags. Check the original sources before
        interpreting a link. A path alone cannot establish a physical match,
        feasibility or patent coverage.
      </p>
    </section>
  )
}
