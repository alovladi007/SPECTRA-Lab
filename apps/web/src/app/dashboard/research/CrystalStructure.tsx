import React, { useMemo, useRef, useState } from 'react'
import { FileUp, RotateCcw } from 'lucide-react'
import { Export, Range, Reference, save, Stat } from './common'
import { checksum } from './fileDigest'
import type { Relaxation } from './Hypotheses'
import { CrystalStructureView } from './CrystalStructureView'
import {
  analyze,
  cif,
  contactCsv,
  elements,
  formula,
  fromRecord,
  initialSettings,
  maxBytes,
  maxSites,
  packet,
  poscar,
  readStudy,
  structureLibrary,
} from './structureModel'
import type {
  Analysis,
  Neighbor,
  Settings,
  Source,
  StructureRecord,
  Study,
  Vec,
} from './structureModel'
import './structure.css'

const sequence = [1, 2, 3, 4]
const display = (v: Vec) => v.map((n) => n.toFixed(4)).join('   ')
function start(source: Source): Study {
  const settings = initialSettings()
  if (source.id === 'agm003157600') {
    settings.repeats = [2, 2, 2]
    settings.focus = 14
  }
  return { source, settings }
}

function Contacts({
  rows,
  focus,
  choose,
  measurement,
  change,
}: {
  rows: Neighbor[]
  focus: number
  choose: (site: number) => void
  measurement: Analysis['measurement']
  change: Change
}) {
  const [page, setPage] = useState(0)
  const { a, b } = measurement ?? { a: 0, b: 1 }
  const size = 50,
    current = rows.length > page * size ? page : 0
  const choices = (exclude: number) =>
    rows.slice(0, 250).map(({ site, element, image }, i) => (
      <option key={i} value={i} disabled={i === exclude}>
        {i + 1} · {element} #{site + 1} [{image.join(' ')}]
      </option>
    ))
  return (
    <div className="sp-panel">
      <div className="sp-row">
        <h3>Periodic neighbors</h3>
        <Export
          label="Export contacts"
          action={() =>
            save('SPECTRA-contacts.csv', contactCsv(rows, focus), 'text/csv')
          }
        />
      </div>
      {!rows.length ? (
        <p>
          No occupied site falls within the radius. Increase the cutoff to
          include more sites.
        </p>
      ) : (
        <>
          <p>
            Image indices give the translation along the supercell vectors a, b
            and c. Select a site to center the next measurement on its copy in
            the cell.
          </p>
          {measurement && (
            <div className="sp-fields">
              <label>
                Neighbor A
                <select
                  value={a}
                  onChange={(e) => change({ pair: [+e.target.value, b] })}
                >
                  {choices(b)}
                </select>
              </label>
              <label>
                Neighbor B
                <select
                  value={b}
                  onChange={(e) => change({ pair: [a, +e.target.value] })}
                >
                  {choices(a)}
                </select>
              </label>
              <div className="sp-readout" aria-live="polite">
                <span>A – #{focus + 1} – B</span>
                <b>{measurement.degrees.toFixed(3)}°</b>
              </div>
            </div>
          )}
          {rows.length > 250 && (
            <small>Angle selectors list the closest 250 contacts.</small>
          )}
          <div className="sp-scroll">
            <table aria-label="Periodic contacts">
              <thead>
                <tr>
                  <th>#</th>
                  <th>Site</th>
                  <th>Image</th>
                  <th>Δx · Å</th>
                  <th>Δy · Å</th>
                  <th>Δz · Å</th>
                  <th>Distance · Å</th>
                </tr>
              </thead>
              <tbody>
                {rows
                  .slice(current * size, (current + 1) * size)
                  .map((r, i) => {
                    const index = current * size + i
                    return (
                      <tr
                        key={index}
                        data-on={
                          rows.length > 1 && (index === a || index === b)
                        }
                      >
                        <td>{index + 1}</td>
                        <td>
                          <button
                            type="button"
                            className="sp-link"
                            onClick={() => choose(r.site)}
                          >
                            {r.element} #{r.site + 1}
                          </button>
                        </td>
                        <td>[{r.image.join(' ')}]</td>
                        {r.delta.map((v, k) => (
                          <td key={k}>{v.toFixed(5)}</td>
                        ))}
                        <td>
                          <b>{r.distance.toFixed(5)}</b>
                        </td>
                      </tr>
                    )
                  })}
              </tbody>
            </table>
          </div>
          {rows.length > size && (
            <div className="sp-row">
              <small>
                {current * size + 1}–
                {Math.min((current + 1) * size, rows.length)} of {rows.length}
              </small>
              <div className="sp-segment">
                <button
                  type="button"
                  disabled={!current}
                  onClick={() => setPage(current - 1)}
                >
                  Previous
                </button>
                <button
                  type="button"
                  disabled={(current + 1) * size >= rows.length}
                  onClick={() => setPage(current + 1)}
                >
                  Next
                </button>
              </div>
            </div>
          )}
        </>
      )}
    </div>
  )
}

type Change = (settings: Partial<Settings>) => void
function Defects({
  analysis,
  settings,
  change,
}: {
  analysis: Analysis
  settings: Settings
  change: Change
}) {
  const { frame, vacancies, substitutions, changesPerCm3 } = analysis
  const { focus, edits } = settings
  const site = frame.sites[focus]
  const [chosen, setChosen] = useState('')
  const replacement =
    chosen === site.original || chosen === site.element ? '' : chosen
  function edit(to: string | null) {
    const next = edits.filter((e) => e.site !== focus)
    if (to !== site.original) next.push({ site: focus, to })
    change({ edits: next })
    setChosen('')
  }
  return (
    <div className="sp-tools">
      <div className="sp-row">
        <h3>Point defects</h3>
        <button
          type="button"
          disabled={!edits.length}
          className="sp-link"
          onClick={() => change({ edits: [] })}
        >
          Clear all
        </button>
      </div>
      <label>
        Replace {site.original} at site #{focus + 1}
        <select value={replacement} onChange={(e) => setChosen(e.target.value)}>
          <option value="">Choose element</option>
          {elements
            .filter((el) => el !== site.original && el !== site.element)
            .map((el) => (
              <option key={el}>{el}</option>
            ))}
        </select>
      </label>
      <div className="sp-segment">
        <button
          type="button"
          disabled={!replacement}
          onClick={() => edit(replacement)}
        >
          Substitute
        </button>
        <button
          type="button"
          disabled={!site.element || frame.structure.species.length === 1}
          onClick={() => edit(null)}
        >
          Create vacancy
        </button>
        {site.original !== site.element && (
          <button type="button" onClick={() => edit(site.original)}>
            Restore site
          </button>
        )}
      </div>
      {edits.length > 0 && (
        <>
          <div className="sp-readout">
            <span>
              {vacancies} vacant · {substitutions} replaced
            </span>
            {analysis.projectedChangesPerCm2 === undefined ? (
              <b>{changesPerCm3.toExponential(3)} changes/cm³</b>
            ) : (
              <b>
                {analysis.projectedChangesPerCm2.toExponential(3)} changes/cm²
              </b>
            )}
          </div>
          <div
            className="sp-segment sp-crystal-edits"
            aria-label="Edited sites"
            role="group"
          >
            {edits.map((e) => (
              <button
                type="button"
                key={e.site}
                aria-pressed={e.site === focus}
                onClick={() => change({ focus: e.site })}
              >
                #{e.site + 1} · {frame.sites[e.site].original} →{' '}
                {e.to ?? 'vacancy'}
              </button>
            ))}
          </div>
        </>
      )}
      <small>
        Changes repeat with the supercell. Vacancy distances use the empty
        position as the origin. Edits leave other atoms fixed. Energies, charge
        states and relaxation require separate calculations.
      </small>
    </div>
  )
}

function CellControls({
  analysis,
  study,
  change,
}: {
  analysis: Analysis
  study: Study
  change: Change
}) {
  const { settings, source } = study
  const { frame } = analysis
  const { focus, repeats, edits, cutoff } = settings
  const selected = frame.sites[focus]
  return (
    <aside className="sp-panel sp-tools">
      <div className="sp-row">
        <h3>Supercell</h3>
        <small>{source.cell.species.length} sites per input cell</small>
      </div>
      <div className="sp-crystal-trio">
        {['a', 'b', 'c'].map((name, i) => (
          <label key={name}>
            Repeat {name}
            <select
              value={repeats[i]}
              disabled={!!edits.length}
              onChange={(event) => {
                const next: Vec = [...repeats]
                next[i] = +event.target.value
                change({ repeats: next, focus: selected.source })
              }}
            >
              {sequence.map((n) => (
                <option
                  key={n}
                  value={n}
                  disabled={
                    (n * frame.sites.length) / repeats[i] > maxSites ||
                    n * Math.hypot(...source.cell.lattice[i]) > 1000
                  }
                >
                  {n}×
                </option>
              ))}
            </select>
          </label>
        ))}
      </div>
      {edits.length > 0 && (
        <small>Clear changes to resize the supercell.</small>
      )}
      <label>
        Selected site
        <select
          value={focus}
          onChange={(e) => change({ focus: +e.target.value })}
        >
          {frame.sites.map((site, k) => (
            <option key={k} value={k}>
              #{k + 1} · {site.element ?? 'Vacancy'} · copy [
              {site.copy.join(' ')}]
            </option>
          ))}
        </select>
      </label>
      <div className="sp-crystal-coords">
        <span>Fractional</span>
        <b>{display(selected.fractional)}</b>
        <span>Cartesian · Å</span>
        <b>{display(selected.xyz)}</b>
      </div>
      <Range
        label="Contact cutoff"
        min={0.5}
        max={6}
        value={cutoff}
        step={0.05}
        unit="Å"
        change={(cutoff) => change({ cutoff })}
      />
      <hr />
      <Defects
        key={source.id}
        analysis={analysis}
        settings={settings}
        change={change}
      />
    </aside>
  )
}

export function CrystalStructure({
  relax,
  structures,
  initialId,
  external,
}: {
  relax: Relaxation[]
  structures: StructureRecord[]
  initialId?: string
  external?: StructureRecord
}) {
  const { library, problem } = useMemo(() => {
    const base = structureLibrary(structures, relax)
    if (external) {
      try {
        const source = fromRecord(external)
        analyze(start(source))
        return {
          library: [source, ...base.filter((s) => s.id !== source.id)],
          problem: '',
        }
      } catch (e) {
        return {
          library: base,
          problem:
            'Cannot open this external cell. ' +
            (e instanceof Error ? e.message : 'Check the source data.'),
        }
      }
    }
    return { library: base, problem: '' }
  }, [relax, structures, external])
  const id = external?.id ?? initialId ?? library[0].id
  const match = library.find((s) => s.id === id)
  return (
    <Workbench
      key={[id, external?.source, external?.cell_digest].join('|')}
      library={library}
      active={match ?? library[0]}
      warning={
        problem ||
        (!match
          ? 'The requested ID is absent. Showing the first library structure.'
          : '')
      }
    />
  )
}

function Workbench({
  library,
  active,
  warning,
}: {
  library: Source[]
  active: Source
  warning: string
}) {
  const [study, setStudy] = useState(() => start(active))
  const { source, settings } = study
  const { focus } = settings
  const [error, setError] = useState(warning)
  const [busy, setBusy] = useState(false)
  const [message, setMessage] = useState('')
  const input = useRef<HTMLInputElement>(null)
  const analysis = useMemo(() => analyze(study), [study])
  const { frame, rows } = analysis
  const selected = frame.sites[focus]
  const choose = (site: number) => change({ focus: site })
  function load(next: Study, notice = '') {
    try {
      analyze(next)
      setStudy(next)
      setError('')
      setMessage(notice)
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Check the selected settings.')
    }
  }
  const change = (next: Partial<Settings>) => {
    const updated = { ...settings, ...next }
    if (!next.pair) delete updated.pair
    load({ source, settings: updated })
  }
  async function importFile(file: File) {
    if (busy) return
    setBusy(true)
    setMessage('')
    try {
      if (file.size > maxBytes)
        throw Error('Choose a file no larger than 2 MiB.')
      const bytes = await file.arrayBuffer()
      const text = new TextDecoder('utf-8', { fatal: true }).decode(bytes)
      const hash = await checksum(bytes)
      load(
        readStudy(text, hash, library),
        'Loaded locally. File SHA-256 ' + hash,
      )
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Could not read this file.')
    } finally {
      setBusy(false)
    }
  }
  const main = library.filter((s) => s.metadata)
  const models = library.filter((s) => !s.metadata)
  const metadata = source.metadata
  const output = frame.structure
  return (
    <div className="sp-work sp-crystal">
      <div className="sp-heading">
        <div>
          <h2>Crystal structures</h2>
          <p>
            Build a supercell, measure periodic contacts and explore vacancies
            or substitutions.
          </p>
        </div>
        <Export
          label="Export structure study"
          action={() =>
            save(
              'SPECTRA-structure.json',
              JSON.stringify(packet(study)),
              'application/json',
            )
          }
        />
      </div>
      <div className="sp-panel">
        <div className="sp-crystal-inputs">
          <label>
            Structure library
            <select
              value={source.id}
              disabled={busy}
              onChange={(e) => {
                const entry = library.find((s) => s.id === e.target.value)
                if (entry) load(start(entry))
              }}
            >
              {source.id.startsWith('local-') && (
                <option value={source.id}>
                  Local · {formula(source.cell.species, true)} ·{' '}
                  {source.id.slice(6, 18)}…
                </option>
              )}
              <optgroup label="Calculated structures">
                {main.map((s) => (
                  <option key={s.id} value={s.id}>
                    {s.description} · {s.id}
                  </option>
                ))}
              </optgroup>
              <optgroup label="Alexandria parents and CHGNet hypotheses">
                {models.map((s) => (
                  <option key={s.id} value={s.id}>
                    {s.description} · {s.id}
                  </option>
                ))}
              </optgroup>
            </select>
          </label>
          <div className="sp-segment">
            <button
              type="button"
              className="sp-action"
              disabled={busy}
              onClick={() => input.current?.click()}
            >
              <FileUp size={15} />
              {busy ? 'Reading…' : 'Import POSCAR or JSON'}
            </button>
            <input
              type="file"
              aria-label="Local crystal file"
              ref={input}
              hidden
              style={{ display: 'none' }}
              onChange={(e) => {
                const file = e.target.files?.[0]
                e.target.value = ''
                if (file) void importFile(file)
              }}
            />
            <button
              type="button"
              disabled={busy}
              className="sp-link"
              onClick={() => load({ source, settings: initialSettings() })}
            >
              <RotateCcw size={14} />
              Original cell
            </button>
          </div>
        </div>
        {metadata && (
          <p>
            {metadata.source}
            {metadata.source?.endsWith(metadata.method)
              ? ''
              : ' · ' + metadata.method}{' '}
            · {source.id} · row {metadata.ordinal}
            {metadata.gap !== null &&
              ' · input gap ' + metadata.gap.toFixed(4) + ' eV'}
          </p>
        )}
        {analysis.abAreaAngstrom2 !== undefined && (
          <p>
            The a–b face spans {analysis.abAreaAngstrom2.toFixed(3)} Å². Areal
            density includes all edits across {settings.repeats[2]} c-axis{' '}
            {settings.repeats[2] === 1 ? 'copy' : 'copies'}. The vacuum spacing
            remains in the volume.
          </p>
        )}
        {source.warning && <p className="sp-warning">{source.warning}</p>}
        <details>
          <summary>Import formats and attribution</summary>
          <small>{source.credit}</small>
          {metadata?.cell_digest && (
            <small> Cell SHA-256 {metadata.cell_digest}</small>
          )}
          <p>
            Use a VASP 5+ POSCAR with one positive scale and Direct or Cartesian
            positions. For JSON, provide <code>lattice</code> (row vectors in
            Å), <code>species</code> and <code>coords</code> (fractional
            triples), or a previous structure study. The app recalculates
            reports on import. Open the same external dataset record first when
            restoring a live-only study.
          </p>
          <p>
            Files stay in this browser. The limit is 2 MiB, 512 sites and four
            repeats per axis. All three directions are periodic. Export before
            switching structures or tabs. The JSON includes coordinates,
            attribution and edits.
          </p>
          <p>
            <Reference href="https://doi.org/10.6084/m9.figshare.6815699.v11">
              JARVIS-DFT 3D
            </Reference>{' '}
            ·{' '}
            <Reference href="https://doi.org/10.1088/2515-7639/ae6620">
              Alexandria
            </Reference>{' '}
            ·{' '}
            <Reference href="https://creativecommons.org/licenses/by/4.0/">
              CC BY 4.0
            </Reference>
          </p>
        </details>
        {error && (
          <p className="sp-warning" role="alert">
            {error}
          </p>
        )}
        {message && (
          <p role="status" className="sp-readout">
            {message}
          </p>
        )}
      </div>
      <div className="sp-layout">
        <section className="sp-panel">
          <div className="sp-stats">
            <Stat
              label="Occupied sites"
              value={String(output.species.length)}
              detail={'of ' + frame.sites.length + ' positions'}
            />
            <Stat
              label="Volume · Å³"
              value={frame.volume.toFixed(2)}
              detail={settings.repeats.join(' × ') + ' cell'}
            />
            <Stat
              label="Contacts"
              value={String(rows.length)}
              detail={
                rows.length
                  ? 'nearest ' + rows[0].distance.toFixed(4) + ' Å'
                  : 'within ' + settings.cutoff + ' Å'
              }
            />
          </div>
          <CrystalStructureView
            frame={frame}
            rows={rows}
            focus={focus}
            cutoff={settings.cutoff}
            choose={choose}
          />
          <div className="sp-readout">
            <span>
              #{focus + 1} · {selected.element ?? 'Vacancy'} · input site #
              {selected.source + 1}
            </span>
            <b>{formula(output.species)}</b>
          </div>
          <details>
            <summary>Lattice vectors and angles</summary>
            <div className="sp-scroll">
              <table aria-label="Supercell lattice">
                <thead>
                  <tr>
                    <th>Axis</th>
                    <th>x · Å</th>
                    <th>y · Å</th>
                    <th>z · Å</th>
                    <th>Length · Å</th>
                    <th>Angle</th>
                  </tr>
                </thead>
                <tbody>
                  {frame.lattice.map((row, i) => (
                    <tr key={i}>
                      <td>{'abc'[i]}</td>
                      {row.map((n, j) => (
                        <td key={j}>{n.toFixed(5)}</td>
                      ))}
                      <td>{frame.lengths[i].toFixed(5)}</td>
                      <td>
                        {'αβγ'[i]} {frame.angles[i].toFixed(3)}°
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </details>
          <div className="sp-segment sp-crystal-downloads">
            <Export
              label="Export POSCAR"
              action={() =>
                save('SPECTRA-POSCAR.vasp', poscar(output, source.id))
              }
            />
            <Export
              label="Export CIF"
              action={() => save('SPECTRA-structure.cif', cif(output, source))}
            />
          </div>
          <p>
            <small>
              Exports contain occupied sites only. CIF lists the full cell in
              P1. POSCAR groups sites by element. Keep the study JSON for
              original indices and source details.
            </small>
          </p>
        </section>
        <CellControls analysis={analysis} study={study} change={change} />
      </div>
      <Contacts
        key={
          source.id +
          '-' +
          focus +
          '-' +
          settings.repeats.join('-') +
          '-' +
          settings.edits.length
        }
        rows={rows}
        focus={focus}
        choose={choose}
        measurement={analysis.measurement}
        change={change}
      />
    </div>
  )
}
