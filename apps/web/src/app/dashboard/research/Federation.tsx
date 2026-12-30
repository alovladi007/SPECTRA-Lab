import React, { useEffect, useRef, useState } from 'react'
import { Reference, Export, fmt, save } from './common'
import { reduced } from './materialModel'
import {
  fromRecord,
  parseStrictJson,
  type StructureRecord,
} from './structureModel'
import {
  fileKey,
  parseExchange,
  providerLinks,
  type Exchange,
} from './federationModel'

type Props = {
  initial: string
  open: (id: string, record: StructureRecord) => void
  compare: (label: string) => void
  imports: Exchange[]
  setImports: (files: Exchange[]) => void
}
export function Federation({
  initial,
  open,
  compare,
  imports,
  setImports,
}: Props) {
  const [formula, edit] = useState(initial || 'GaN')
  const [error, report] = useState(''),
    [busy, loading] = useState(false)
  const [match, restrict] = useState(false)
  const token = useRef(0)
  useEffect(
    () => () => {
      token.current++
    },
    [],
  )
  function clear() {
    token.current++
    loading(false)
    report('')
    restrict(false)
    setImports([])
  }
  let links: ReturnType<typeof providerLinks> | undefined,
    key = ''
  try {
    key = reduced(formula.trim())
    links = providerLinks(key)
  } catch {
    links = undefined
  }
  async function read(input: FileList | null) {
    if (!input?.length) return
    const serial = ++token.current
    report('')
    loading(true)
    try {
      const pending = Array.from(input)
      if (
        pending.length > 8 ||
        pending.reduce((n, f) => n + f.size, 0) > 8 * 1024 * 1024
      )
        throw Error('Select up to eight files totaling 8 MiB or less.')
      const next: Exchange[] = []
      for (const file of pending) {
        const bytes = await file.arrayBuffer()
        const hash = Array.from(
          new Uint8Array(await crypto.subtle.digest('SHA-256', bytes)),
          (x) => x.toString(16).padStart(2, '0'),
        ).join('')
        if (serial !== token.current) return
        if (next.some((f) => f.fileHash === hash))
          throw Error('The selection includes the same file twice.')
        if (next.some((f) => fileKey(f.fileHash) === fileKey(hash)))
          throw Error(
            'These files share a lookup prefix. Import them separately.',
          )
        const data = parseStrictJson(
          new TextDecoder('utf-8', { fatal: true }).decode(bytes),
        )
        next.push(parseExchange(data, hash, fromRecord, reduced))
      }
      setImports(next)
    } catch (e) {
      if (serial === token.current) {
        report(
          e instanceof Error ? e.message : 'Could not read the selected files.',
        )
      }
    } finally {
      if (serial === token.current) loading(false)
    }
  }
  function keep(f: string) {
    if (!match) return true
    try {
      return Boolean(key) && reduced(f) === key
    } catch {
      return false
    }
  }
  const rows = imports.flatMap((file) =>
    file.rows.filter((row) => keep(row.formula)).map((row) => ({ file, row })),
  )
  const ready = rows.filter(({ row }) => row.cell).length
  return (
    <>
      <div className="sp-heading">
        <div>
          <h2>External structures</h2>
          <p>
            Compare local files from NOMAD, AFLOW and other OPTIMADE
            repositories.
          </p>
        </div>
      </div>
      <div className="sp-layout">
        <section className="sp-panel">
          <h3>Find source files</h3>
          <p>
            Open a public query, then save the JSON response. Following a link
            sends the formula or element set to that provider.
          </p>
          <label className="sp-ext-field">
            External formula
            <input
              value={formula}
              maxLength={80}
              onChange={(e) => edit(e.target.value)}
            />
          </label>
          {links ? (
            <div className="sp-row">
              <Reference href={links.nomad}>NOMAD · exact formula</Reference>
              <Reference href={links.aflow}>AFLOW · element set</Reference>
            </div>
          ) : (
            <p role="alert">
              Use a plain integer formula with one to ten elements.
            </p>
          )}
          <p className="sp-note">
            These queries request the first 25 records. AFLOW can include other
            stoichiometries. Save its native AFLUX output to retain relaxed cell
            geometry. Access depends on each service.
          </p>
        </section>
        <section className="sp-panel">
          <div className="sp-row">
            <h3>Read files locally</h3>
            {(imports.length > 0 || busy) && (
              <button type="button" className="sp-link" onClick={clear}>
                Clear imports
              </button>
            )}
          </div>
          <p>
            Imports stay in browser memory across Studio views until you clear
            them, replace them or reload Studio. Clearing the list leaves any
            cell already open in Crystal structures available.
          </p>
          <label className="sp-ext-field">
            OPTIMADE or AFLUX JSON
            <input
              type="file"
              accept=".json,application/json"
              multiple
              disabled={busy}
              onChange={(e) => {
                void read(e.target.files)
                e.target.value = ''
              }}
            />
          </label>
          <p className="sp-note">
            Choose all replacement files together. Select up to eight files
            totaling 8 MiB, up to 500 entries each. Only fully occupied,
            three-dimensional cells with 1–512 sites can open in the editor.
            Keep source files for replay.
          </p>
          {busy && (
            <p role="status">Checking coordinates and source records…</p>
          )}
          {error && (
            <p className="sp-warning" role="alert">
              {error}
              {imports.length > 0 && ' Previous imports are unchanged.'}
            </p>
          )}
        </section>
      </div>
      {!!imports.length && !busy && (
        <section className="sp-panel" aria-label="Imported structures">
          <div className="sp-row">
            <h3>
              {fmt(ready)} usable cells in {fmt(rows.length)} rows
            </h3>
            <Export
              label="Export import audit"
              action={() =>
                save(
                  'spectra-structure-import.json',
                  JSON.stringify(
                    {
                      schema: 'spectra.federation.v1',
                      filter: match ? key : null,
                      files: imports.map(({ rows, ...meta }) => ({
                        ...meta,
                        rows: rows
                          .filter((r) => keep(r.formula))
                          .map(({ cell, ...r }) => ({
                            ...r,
                            accepted: !!cell,
                          })),
                      })),
                    },
                    null,
                    2,
                  ),
                  'application/json',
                )
              }
            />
          </div>
          <p className="sp-note">
            Each row belongs to its own response. The same calculation may occur
            in several files. These rows do not change the indexed release
            totals. Check the provider’s terms and source references.
          </p>
          {imports.map((f) => (
            <details key={f.fileHash} className="sp-source">
              <summary>
                {f.provider} · {f.api} · {fmt(f.rows.length)} rows ·{' '}
                {fileKey(f.fileHash)}
              </summary>
              <p>
                File SHA-256 · <code>{f.fileHash}</code>
              </p>
              {f.total !== null && (
                <p>
                  Provider reported {fmt(f.total)} matches for this query.{' '}
                  {f.more ? 'Further pages available.' : ''}
                </p>
              )}
            </details>
          ))}
          <label className="sp-ext-option">
            <input
              type="checkbox"
              checked={match}
              onChange={(e) => restrict(e.target.checked)}
            />{' '}
            Only matching formula
          </label>
          <div className="sp-scroll">
            <table>
              <thead>
                <tr>
                  <th>Source and ID</th>
                  <th>Formula</th>
                  <th>Sites</th>
                  <th>Gap (eV)</th>
                  <th>Formation (eV/atom)</th>
                  <th>Structure</th>
                </tr>
              </thead>
              <tbody>
                {rows.map(({ file, row }) => (
                  <tr key={row.lookupId}>
                    <td>
                      {file.provider} · {fileKey(file.fileHash)}
                      <br />
                      {row.id}
                    </td>
                    <td>
                      {row.cell ? (
                        <button
                          className="sp-link"
                          onClick={() => compare(row.formula)}
                        >
                          {row.formula}
                        </button>
                      ) : (
                        row.formula || '—'
                      )}
                    </td>
                    <td>{row.sites || '—'}</td>
                    <td>{row.gap ?? '—'}</td>
                    <td>{row.formation ?? '—'}</td>
                    <td>
                      {row.cell ? (
                        <button
                          className="sp-link"
                          aria-label={
                            'Open cell ' +
                            row.id +
                            ' from ' +
                            fileKey(file.fileHash)
                          }
                          onClick={() => open(row.cell!.id, row.cell!)}
                        >
                          View cell
                        </button>
                      ) : (
                        row.reason
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </>
  )
}
