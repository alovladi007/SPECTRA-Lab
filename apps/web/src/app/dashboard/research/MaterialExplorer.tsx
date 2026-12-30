import React, { useEffect, useRef, useState } from 'react'
import { ChevronLeft, ChevronRight, Search } from 'lucide-react'
import { Export, Reference, Stat, fmt, save } from './common'
import { StudyTable } from './StudyViewport'
import type { Load } from './loadTab'
import { BinaryDiagram } from './BinaryDiagram'
import {
  initial,
  localSearch,
  request,
  sources,
  type Filter,
  type MaterialRow,
  type Materials,
  type Mounts,
  type SourceKey,
} from './materialModel'
import { fromRecord, type StructureRecord } from './structureModel'
import './materials.css'

type Props = {
  data: Materials
  structures: StructureRecord[]
  offline: boolean
  fetcher: Load
  open: (id: string, record?: StructureRecord) => void
  initialFormula?: string
}
type Mode = 'Compare calculations' | 'Binary diagrams' | 'Source coverage'
type Result = {
  source: SourceKey
  scope: 'mount' | 'sample'
  rows: MaterialRow[]
  more: boolean
  error?: string
}
const limit = 40
const fixed = (n: number | null) => (n === null ? '—' : n.toFixed(4))
const sourceNames: Record<SourceKey, string> = {
  pbe: 'Alexandria',
  bulk: 'JARVIS 3D',
  '2d': 'JARVIS 2D',
  oqmd: 'OQMD',
  mp: 'MP 2020',
}
function Summary({ data, mounts }: { data: Materials; mounts: Mounts }) {
  const ready = sources.filter((k) => mounts[k] === 'ready')
  return (
    <section className="sp-panel">
      <h2>Source coverage</h2>
      <p>
        Each source keeps its own identifiers, energy conventions and release
        date. A composition match alone cannot establish structural identity.
      </p>
      <div className="sp-stats">
        <Stat
          label="Indexed across releases"
          value={fmt(sources.reduce((n, k) => n + data.sources[k].rows, 0))}
          detail="Source records, including overlapping materials"
        />
        <Stat
          label="Available from mounts"
          value={fmt(ready.reduce((n, k) => n + data.sources[k].rows, 0))}
          detail={ready.length + ' connected archives'}
        />
        <Stat
          label="Portable records"
          value={fmt(data.rows.length)}
          detail={fmt(Object.keys(data.formulas).length) + ' selected formulas'}
        />
      </div>
      {sources.map((k) => {
        const s = data.sources[k]
        return (
          <details key={k} className="sp-source">
            <summary>
              {s.label} · {fmt(s.rows)} records ·{' '}
              {mounts[k] === 'ready'
                ? 'Connected'
                : mounts[k] === 'invalid'
                  ? 'Check mount'
                  : 'Not mounted'}
            </summary>
            <p>
              {fmt(s.raw)} input rows · {fmt(s.compositions)} reduced
              compositions ·{' '}
              {fmt(data.rows.filter((r) => r.source === k).length)} rows in the
              portable sample
            </p>
            {!!Object.keys(s.excluded).length && (
              <p>
                Exclusions ·{' '}
                {Object.entries(s.excluded)
                  .map(([name, n]) => fmt(n) + ' ' + name.replaceAll('_', ' '))
                  .join(' · ')}
              </p>
            )}
            <p>
              {k === 'pbe' ? 'Manifest' : 'Archive'} SHA-256 ·{' '}
              <code>{s.sha256}</code>
            </p>
            <Reference href={'https://doi.org/' + s.doi}>{s.doi}</Reference>
            {' · '}
            <Reference href={s.url}>Original source</Reference>
          </details>
        )
      })}
      <p className="sp-note">
        SPECTRA normalized the source fields and grouped integer compositions.
        Alexandria (Cavignac et al.), JARVIS (K. Choudhary) and OQMD (Wolverton
        group) are credited under{' '}
        <Reference href="https://creativecommons.org/licenses/by/4.0/">
          CC BY 4.0
        </Reference>
        . Materials Project rows require a local mount. Historical release
        counts do not describe current upstream coverage.
      </p>
    </section>
  )
}
export function MaterialExplorer({
  data,
  structures,
  offline,
  fetcher,
  open,
  initialFormula,
}: Props) {
  const [mode, selectMode] = useState<Mode>('Compare calculations')
  const defaults = { ...initial, formula: initialFormula || initial.formula }
  const [draft, edit] = useState<Filter>(defaults),
    [applied, apply] = useState<Filter>(defaults)
  const [source, choose] = useState<SourceKey | 'all'>('all'),
    [active, setActive] = useState<SourceKey | 'all'>('all')
  const [mounts, setMounts] = useState<Mounts | undefined>(
    offline ? {} : undefined,
  )
  const [mountError, setMountError] = useState(false)
  const [page, setPage] = useState(0),
    [groups, update] = useState<Result[] | undefined>()
  const [problem, fail] = useState(''),
    [selected, select] = useState<MaterialRow>()
  const [loadingCell, setLoadingCell] = useState(false),
    [cellError, report] = useState('')
  const cellRequest = useRef<AbortController | null>(null)
  useEffect(() => {
    if (offline) return
    const c = new AbortController()
    fetcher('/materials/mounts', undefined, c.signal)
      .then((v) => {
        if (!c.signal.aborted) setMounts(v as Mounts)
      })
      .catch(() => {
        if (!c.signal.aborted) {
          setMountError(true)
          setMounts({})
        }
      })
    return () => c.abort()
  }, [offline, fetcher])
  useEffect(() => {
    if (!mounts) return
    const c = new AbortController()
    const query = request(applied)
    const keys = active === 'all' ? sources : [active]
    const offset = page * limit
    update(undefined)
    select(undefined)
    report('')
    setLoadingCell(false)
    const load = async (key: SourceKey): Promise<Result> => {
      if (mounts[key] === 'ready') {
        try {
          const response = (await fetcher(
            '/materials/search',
            { ...query, source: key, limit, offset },
            c.signal,
          )) as {
            rows: MaterialRow[]
            more: boolean
            archive: { sha256: string }
          }
          if (response.archive.sha256 !== data.sources[key].sha256)
            throw Error('Source revision mismatch')
          return {
            source: key,
            scope: 'mount',
            rows: response.rows,
            more: response.more,
          }
        } catch (e) {
          return {
            source: key,
            scope: 'mount',
            error: e instanceof Error ? e.message : 'Search unavailable',
            rows: [],
            more: false,
          }
        }
      }
      const rows = localSearch(data, key, applied)
      return {
        source: key,
        scope: 'sample',
        rows: rows.slice(offset, offset + limit),
        more: rows.length > offset + limit,
      }
    }
    Promise.all(keys.map(load)).then((list) => {
      if (!c.signal.aborted) {
        update(list)
        const candidates = list.flatMap((g) => g.rows)
        select(
          candidates.find(
            (r) =>
              (r.source === 'pbe' || r.source === 'bulk') &&
              structures.some((s) => s.id === r.id),
          ) ?? candidates[0],
        )
      }
    })
    return () => {
      c.abort()
      cellRequest.current?.abort()
    }
  }, [mounts, applied, active, page, data, fetcher, structures])
  function submit(f: Filter, key: SourceKey | 'all') {
    try {
      request(f)
      apply({ ...f })
      setActive(key)
      setPage(0)
      fail('')
      report('')
      update(undefined)
    } catch (e) {
      fail(e instanceof Error ? e.message : 'Invalid filter')
    }
  }
  function preset(formula: string) {
    const f = { ...initial, formula }
    edit(f)
    choose('all')
    submit(f, 'all')
    selectMode('Compare calculations')
  }
  const hasCell = (r: MaterialRow) =>
    ((r.source === 'pbe' || r.source === 'bulk') &&
      structures.some((s) => s.id === r.id)) ||
    (r.source !== 'pbe' && mounts?.[r.source] === 'ready')
  async function openCell(r: MaterialRow) {
    if (
      (r.source === 'pbe' || r.source === 'bulk') &&
      structures.some((s) => s.id === r.id)
    )
      return open(r.id)
    cellRequest.current?.abort()
    const c = new AbortController()
    cellRequest.current = c
    setLoadingCell(true)
    report('')
    try {
      const value = (await fetcher(
        '/materials/cell/' + r.source + '/' + encodeURIComponent(r.id),
        undefined,
        c.signal,
      )) as StructureRecord
      if (c.signal.aborted) return
      if (
        value.id !== r.id ||
        value.cell_digest !== r.cell_digest ||
        value.ordinal !== r.ordinal ||
        value.source !== data.sources[r.source].label
      )
        throw Error('Structure provenance changed. Search again.')
      fromRecord(value)
      open(r.id, value)
    } catch (e) {
      if (!c.signal.aborted)
        report(e instanceof Error ? e.message : 'Structure unavailable')
    } finally {
      if (!c.signal.aborted) setLoadingCell(false)
    }
  }
  const rows = groups?.flatMap((g) => g.rows) ?? []
  const pending =
    source !== active || JSON.stringify(draft) !== JSON.stringify(applied)
  function exportPage() {
    const packet = {
      schema: 'spectra.materials.search.v1',
      filter: request(applied),
      source: active,
      page,
      limit,
      groups,
      units: { gap: 'eV', formation: 'eV/atom', hull: 'eV/atom' },
      sources: data.sources,
      selection: selected ? [selected.source, selected.id] : null,
    }
    save(
      'SPECTRA-materials-page.json',
      JSON.stringify(packet, null, 2),
      'application/json',
    )
  }
  return (
    <>
      <div
        className="sp-segment sp-material-nav"
        role="group"
        aria-label="Materials views"
      >
        {(
          [
            'Compare calculations',
            'Binary diagrams',
            'Source coverage',
          ] as Mode[]
        ).map((t) => (
          <button
            key={t}
            aria-pressed={mode === t}
            onClick={() => selectMode(t)}
          >
            {t}
          </button>
        ))}
      </div>
      {mode === 'Source coverage' ? (
        <Summary data={data} mounts={mounts ?? {}} />
      ) : mode === 'Binary diagrams' ? (
        <BinaryDiagram data={data} compare={preset} />
      ) : (
        <>
          <div className="sp-heading">
            <div>
              <h2>Materials search</h2>
              <p>
                Compare calculations by formula, source identifier or energy
                window.
              </p>
            </div>
            {!!groups && rows.length > 0 && (
              <Export label="Export results page" action={exportPage} />
            )}
          </div>
          <form
            className="sp-panel sp-material-form"
            onSubmit={(e) => {
              e.preventDefault()
              submit(draft, source)
            }}
          >
            <div className="sp-material-fields">
              <label>
                Formula
                <input
                  list="sp-formulas"
                  placeholder="Any formula"
                  value={draft.formula}
                  onChange={(e) => edit({ ...draft, formula: e.target.value })}
                />
              </label>
              <datalist id="sp-formulas">
                {Object.values(data.formulas)
                  .sort()
                  .map((f) => (
                    <option key={f}>{f}</option>
                  ))}
              </datalist>
              <label>
                Data source
                <select
                  value={source}
                  onChange={(e) => choose(e.target.value as typeof source)}
                >
                  <option value="all">All sources</option>
                  {sources.map((k) => (
                    <option key={k} value={k}>
                      {sourceNames[k]}
                    </option>
                  ))}
                </select>
              </label>
              <label>
                Record ID
                <input
                  placeholder="Any identifier"
                  value={draft.identifier}
                  onChange={(e) =>
                    edit({
                      ...draft,
                      identifier: e.target.value,
                      formula: e.target.value ? '' : draft.formula,
                    })
                  }
                />
              </label>
              <button className="sp-action" type="submit">
                <Search size={16} />
                Search materials
              </button>
            </div>
            <details>
              <summary>Element, symmetry and energy filters</summary>
              <div className="sp-material-fields">
                {(
                  [
                    ['element', 'Element'],
                    ['space_group', 'Space group'],
                    ['gap_min', 'Min gap (eV)'],
                    ['gap_max', 'Max gap (eV)'],
                    ['max_hull', 'Max hull (eV/atom)'],
                  ] as const
                ).map(([key, title]) => (
                  <label key={key}>
                    {title}
                    <input
                      inputMode={key === 'element' ? 'text' : 'decimal'}
                      placeholder="Any"
                      value={draft[key]}
                      onChange={(e) =>
                        edit({ ...draft, [key]: e.target.value })
                      }
                    />
                  </label>
                ))}
              </div>
            </details>
            <div className="sp-material-presets">
              <span>Examples</span>
              {['GaAs', 'Si', 'GaN', 'SiC', 'MoS2', 'ZnO'].map((f) => (
                <button
                  key={f}
                  type="button"
                  className="sp-link"
                  onClick={() => preset(f)}
                >
                  {f}
                </button>
              ))}
              <button
                type="button"
                className="sp-link"
                onClick={() => preset('')}
              >
                Clear filters
              </button>
            </div>
            {problem ? (
              <p className="sp-note" role="alert">
                {problem}
              </p>
            ) : (
              pending && (
                <p className="sp-note" role="status">
                  Search to apply your changes. The results below still use the
                  previous filters.
                </p>
              )
            )}
            {mountError && (
              <p className="sp-note" role="alert">
                Mount status unavailable. Showing the portable sample only.
              </p>
            )}
          </form>
          {!groups ? (
            <section className="sp-panel" role="status">
              Checking sources…
            </section>
          ) : (
            <>
              <div className="sp-material-totals">
                {groups.map((g) => (
                  <div key={g.source}>
                    <span>{sourceNames[g.source]}</span>
                    <strong>
                      {g.error
                        ? 'Unavailable'
                        : g.source === 'mp' && g.scope === 'sample'
                          ? 'Not mounted'
                          : g.rows.length + (g.more ? '+' : '')}
                    </strong>
                    <small>
                      {g.scope === 'mount'
                        ? 'Full index'
                        : mounts?.[g.source] === 'invalid'
                          ? 'Check mount · sample'
                          : g.source === 'mp'
                            ? 'Local index required'
                            : 'Portable sample'}
                    </small>
                  </div>
                ))}
              </div>
              {groups.map(
                (g) =>
                  g.error && (
                    <p key={g.source} role="alert" className="sp-note">
                      {sourceNames[g.source]} · {g.error}
                    </p>
                  ),
              )}
              <div className="sp-layout">
                <section className="sp-panel sp-material-results">
                  <div className="sp-row">
                    <h3>
                      Page {page + 1} · {fmt(rows.length)} records
                    </h3>
                    <div className="sp-segment">
                      <button
                        disabled={page === 0}
                        aria-label="Previous results"
                        onClick={() => setPage(page - 1)}
                      >
                        <ChevronLeft size={17} />
                      </button>
                      <button
                        disabled={
                          !groups.some((g) => g.more) || page * limit >= 10000
                        }
                        aria-label="Next results"
                        onClick={() => setPage(page + 1)}
                      >
                        <ChevronRight size={17} />
                      </button>
                    </div>
                  </div>
                  <p className="sp-note">
                    Up to {limit} rows per source on this page. Gaps use eV.
                    Formation and hull energies use eV per atom. An em dash
                    marks missing data.
                  </p>
                  {page * limit >= 10000 && groups.some((g) => g.more) && (
                    <p className="sp-note">
                      Narrow your search to see further results.
                    </p>
                  )}
                  {rows.length ? (
                    <StudyTable name="Material calculations">
                      <table>
                        <thead>
                          <tr>
                            <th>Source ID</th>
                            <th>Formula</th>
                            <th>SG</th>
                            <th>Gap</th>
                            <th>Formation</th>
                            <th>Hull</th>
                          </tr>
                        </thead>
                        <tbody>
                          {rows.map((r) => (
                            <tr
                              key={r.source + r.id}
                              data-selected={selected === r}
                            >
                              <td>
                                <button
                                  className="sp-link"
                                  aria-pressed={selected === r}
                                  onClick={() => {
                                    cellRequest.current?.abort()
                                    select(r)
                                    report('')
                                    setLoadingCell(false)
                                  }}
                                >
                                  {r.id}
                                </button>
                              </td>
                              <td>{r.formula}</td>
                              <td>{r.sg ?? '—'}</td>
                              <td>{fixed(r.gap)}</td>
                              <td>{fixed(r.formation)}</td>
                              <td>{fixed(r.hull)}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </StudyTable>
                  ) : (
                    <p className="sp-note">
                      No matching records in the available collections. Check
                      source coverage or broaden your filters.
                    </p>
                  )}
                </section>
                {selected && (
                  <section className="sp-panel sp-material-detail">
                    <div className="sp-kicker">
                      {data.sources[selected.source].label}
                    </div>
                    <h3>
                      {selected.formula} · {selected.id}
                    </h3>
                    <div className="sp-material-energy">
                      {fixed(selected.gap)} <small>eV gap</small>
                    </div>
                    <p>
                      {selected.method} · {selected.sites} sites ·{' '}
                      {selected.system}
                    </p>
                    <p>Reduced key · {selected.composition}</p>
                    <p className="sp-note">
                      {selected.shard !== null
                        ? 'Shard ' + selected.shard + ' · '
                        : ''}
                      Row {fmt(selected.ordinal)} (zero based)
                    </p>
                    {hasCell(selected) ? (
                      <button
                        className="sp-action"
                        disabled={loadingCell}
                        onClick={() => openCell(selected)}
                      >
                        {loadingCell
                          ? 'Reading cell…'
                          : 'View crystal structure'}
                      </button>
                    ) : (
                      <p className="sp-note">
                        This record has scalar data only in the current edition.
                      </p>
                    )}
                    {cellError && <p role="alert">{cellError}</p>}
                    <details>
                      <summary>Record provenance</summary>
                      <Reference
                        href={
                          'https://doi.org/' + data.sources[selected.source].doi
                        }
                      >
                        Source reference
                      </Reference>
                      <p>Archive SHA-256</p>
                      <code>
                        {selected.shard === null
                          ? data.sources[selected.source].sha256
                          : data.sources.pbe.files?.[selected.shard][1]}
                      </code>
                      {selected.cell_digest && (
                        <>
                          <p>Cell SHA-256</p>
                          <code>{selected.cell_digest}</code>
                        </>
                      )}
                    </details>
                    <p className="sp-note">
                      Matching formulas may represent different phases. Compare
                      formation energies within a single reference convention.
                      Reported hull values are specific to each release.
                    </p>
                  </section>
                )}
              </div>
            </>
          )}
        </>
      )}
    </>
  )
}
