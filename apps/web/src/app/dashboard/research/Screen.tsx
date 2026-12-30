import React, { useState, useMemo } from 'react'
import {
  screenCollection,
  screenSensitivity,
  type Sensitivity,
  split,
  spread,
} from './crystalSelection'
import {
  credit,
  methods,
  pageSize,
  reopenScreen,
  screenArchive,
  screenTable,
} from './screenArchive'
import { ScreenSensitivity } from './ScreenSensitivity'
import { StudyTable } from './StudyViewport'
import { FamilyDetails, FamilyPopulation } from './FamilyComparison'
import type { FamilyCatalog, FamilyStudy } from './families'
import { Export, fmt, Stat, Reference, save, Range } from './common'

export interface Population {
  rows: number
  portable: number
  composition_count: number
  pbe_positive: number
  direct_window: number
  manifest_sha256: string
}
export type Row = [
  string,
  string,
  string,
  number,
  number,
  number,
  number,
  number | null,
  number,
  number,
  string,
]
export type RecordRow = {
  id: string
  formula: string
  system: string
  sg: number
  gap: number
  direct: number
  hull: number
  formation: number | null
  shard: number
  ordinal: number
  file?: string
  sha256?: string
  composition: string
}
export interface LinkRow extends Omit<RecordRow, 'system' | 'formation'> {
  jid: string
  opt: number
  mbj: number
  prior: number | null
  current: number
  reconstructed: number
  mixture: [string, number][]
}
type Fetcher = (url: string, body?: unknown) => Promise<unknown>
interface Props {
  catalog: FamilyCatalog
  study: FamilyStudy
  pop: Population
  portable: Row[]
  links: LinkRow[]
  full: boolean
  fetcher: Fetcher
  geometry: Record<string, { geometry: string; volume_ratio: number }>
}
export function Screen({
  catalog,
  study,
  pop,
  portable,
  links,
  full,
  fetcher,
  geometry,
}: Props) {
  const [energy, change] = useState(50)
  const comparison = { study, energy, change, credit }
  const [grade, check] = useState('close')
  const [mode, setMode] = useState(0),
    [query, search] = useState(''),
    [element, setEl] = useState(''),
    [group, setGroup] = useState(0)
  const [gapMin, lo] = useState(0.5),
    [gapMax, hi] = useState(3),
    [hull, adjust] = useState(50),
    [direct, setDirect] = useState(50)
  const [pg, page] = useState(0),
    [pick, select] = useState(0),
    [remote, setRemote] = useState<{ rows: RecordRow[]; more: boolean } | null>(
      null,
    )
  const [error, show] = useState(''),
    [working, busy] = useState(false)
  const [opened, notice] = useState('')
  const q = query.trim().toLowerCase(),
    el = element.trim()
  const filters = useMemo(
    () => ({
      gap_min: gapMin,
      gap_max: gapMax,
      max_hull: mode === 1 ? 0 : hull / 1000,
      space_group: group || null,
      direct_margin: direct / 1000,
      element: el || null,
    }),
    [gapMin, gapMax, mode, hull, group, direct, el],
  )
  const [sensitivity, compare] = useState<Sensitivity | null>(null)
  const reset = () => {
    notice('')
    compare(null)
    select(0)
    page(0)
    setRemote(null)
    show('')
  }
  const records = useMemo(
    () => (mode === 1 ? portable.map(split) : []),
    [mode, portable],
  )
  const source = useMemo(
    () =>
      mode === 0
        ? { kind: 'pairs' as const, links, geometry, grade }
        : mode === 1
          ? { kind: 'portable' as const, records }
          : null,
    [mode, links, geometry, grade, records],
  )
  const local = useMemo(
    () => source && screenCollection(source, filters, q),
    [source, filters, q],
  )
  const results = local?.rows ?? remote?.rows ?? []
  const rows =
    mode === 2 ? results : results.slice(pg * pageSize, (pg + 1) * pageSize)
  const active = rows[pick]
  function exportScreen(
    complete: boolean,
    analysis?: Sensitivity,
    table = false,
  ) {
    if (complete && !local) return
    const result = local ?? remote
    if (!result) return
    const data = screenArchive(
      { mode, grade, query: q, filters, page: pg, complete },
      { manifest: pop.manifest_sha256, geometry },
      result,
      analysis,
    )
    if (table) {
      save(
        complete ? 'SPECTRA-screen-cohort.csv' : 'SPECTRA-screen.csv',
        screenTable(data),
        'text/csv;charset=utf-8',
      )
      return
    }
    save(
      analysis
        ? 'SPECTRA-screen-sensitivity.json'
        : complete
          ? 'SPECTRA-screen-cohort.json'
          : 'SPECTRA-screen.json',
      JSON.stringify(data),
      'application/json',
    )
  }
  async function openFile(file: File) {
    busy(true)
    show('')
    notice('')
    try {
      if (file.size > 24 * 1024 * 1024)
        throw Error('Choose a screen JSON up to 24 MiB.')
      const data = JSON.parse(await file.text())
      const saved = await reopenScreen(
        data,
        {
          manifest: pop.manifest_sha256,
          links,
          geometry,
          portable,
          mounted: full ? fetcher : undefined,
        },
        { split, screenCollection, screenSensitivity },
      )
      const f = saved.filters
      setMode(saved.mode)
      check(saved.grade)
      search(saved.query)
      setGroup(f.space_group ?? 0)
      setEl(f.element ?? '')
      lo(f.gap_min)
      hi(f.gap_max)
      adjust(saved.mode === 1 ? 50 : Math.round(f.max_hull * 1000))
      setDirect(Math.round(f.direct_margin * 1000))
      page(saved.page)
      select(0)
      setRemote(saved.remote)
      compare(saved.sensitivity)
      notice(
        'Verified ' +
          fmt(saved.count) +
          ' saved records in ' +
          methods[saved.mode] +
          (saved.complete ? ' · all matches' : ' · page ' + (saved.page + 1)) +
          (saved.sensitivity ? ' · cutoff comparison verified' : '') +
          '.',
      )
    } catch (e) {
      const reason =
        e instanceof SyntaxError
          ? 'Invalid screen JSON.'
          : e instanceof Error
            ? e.message
            : 'Could not reopen this screen.'
      show(reason + ' Current screen retained.')
    } finally {
      busy(false)
    }
  }
  async function run(next: number) {
    notice('')
    busy(true)
    show('')
    setRemote(null)
    try {
      const data = (await fetcher('/screen', {
        ...filters,
        limit: pageSize,
        offset: next * pageSize,
      })) as { rows: RecordRow[]; more: boolean }
      setRemote(data)
      select(0)
      page(next)
    } catch (e) {
      show(e instanceof Error ? e.message : 'Search unavailable')
    } finally {
      busy(false)
    }
  }
  const disabled =
    mode === 2
      ? !remote?.more || (pg + 1) * pageSize > 10000
      : (pg + 1) * pageSize >= results.length
  return (
    <>
      <div className="sp-heading">
        <div>
          <h2>Crystal screening</h2>
          <p>
            {fmt(pop.rows)} PBE calculations across {fmt(pop.composition_count)}{' '}
            reduced compositions.
          </p>
        </div>
        <div className="sp-row">
          {active && (
            <Export label="Export page" action={() => exportScreen(false)} />
          )}
          {local && (
            <Export
              label="Export all matches"
              action={() => exportScreen(true)}
            />
          )}
          {(local || active) && (
            <Export
              label={local ? 'All matches CSV' : 'Page CSV'}
              action={() => exportScreen(!!local, undefined, true)}
            />
          )}
        </div>
      </div>
      <section className="sp-panel">
        <div className="sp-row">
          <h3>Search space</h3>
          <small>{full ? 'Full index mounted' : 'Portable data only'}</small>
        </div>
        <details>
          <summary>Reopen and verify a saved screen</summary>
          <p>
            Choose a page, complete screen or cutoff comparison exported from
            Studio. The recorded settings replace this screen only if the
            results match.
          </p>
          <p className="sp-note">
            Bundled collections are checked locally. A full-index page requires
            signed-in access and sends just the filters and page bounds to the
            mounted index. The JSON file stays in this tab.
          </p>
          <p className="sp-note">
            Keep the JSON with its companion CSV. To verify both from the
            repository, run{' '}
            <code>
              {mode === 2
                ? 'python -m research.replay_screen SPECTRA-screen.json --csv SPECTRA-screen.csv --db data-local/pbe/alexandria.sqlite'
                : 'python -m research.replay_screen SPECTRA-screen-cohort.json --csv SPECTRA-screen-cohort.csv'}
            </code>
          </p>
          <label>
            Open saved screen
            <input
              type="file"
              accept=".json,application/json"
              disabled={working}
              onChange={(e) => {
                const file = e.target.files?.[0]
                e.target.value = ''
                if (file) void openFile(file)
              }}
            />
          </label>
        </details>
        {opened && <p role="status">{opened}</p>}
        <fieldset disabled={working}>
          <div className="sp-fields">
            <label>
              Collection
              <select
                value={mode}
                onChange={(e) => {
                  setMode(+e.target.value)
                  search('')
                  reset()
                }}
              >
                {methods.map((m, i) => (
                  <option key={m} value={i} disabled={i === 2 && !full}>
                    {m}
                  </option>
                ))}
              </select>
            </label>
            {mode !== 2 && (
              <label>
                Formula or ID
                <input
                  type="search"
                  maxLength={4096}
                  value={query}
                  onChange={(e) => {
                    search(e.target.value)
                    reset()
                  }}
                  placeholder="e.g. GaN or JVASP-30"
                />
              </label>
            )}
            {mode === 0 && (
              <label>
                Geometry
                <select
                  value={grade}
                  onChange={(e) => {
                    check(e.target.value)
                    reset()
                  }}
                >
                  <option value="close">Close match</option>
                  <option value="loose">Relaxed only</option>
                  <option value="unresolved">Unresolved</option>
                  <option value="all">All pairs</option>
                </select>
              </label>
            )}
            <label>
              Space group number
              <select
                value={group}
                onChange={(e) => {
                  setGroup(+e.target.value)
                  reset()
                }}
              >
                <option value={0}>Any group</option>
                {Array.from({ length: 230 }, (_, i) => (
                  <option value={i + 1} key={i + 1}>
                    {i + 1}
                  </option>
                ))}
              </select>
            </label>
            <label>
              Require element
              <input
                type="text"
                maxLength={2}
                value={element}
                onChange={(e) => {
                  setEl(e.target.value)
                  reset()
                }}
                placeholder="Exact symbol, e.g. Si"
              />
            </label>
          </div>
          <div className="sp-fields">
            <Range
              label="Minimum gap"
              min={0}
              max={gapMax}
              step={0.05}
              value={gapMin}
              unit="eV"
              change={(v) => {
                lo(v)
                reset()
              }}
            />
            <Range
              label="Maximum gap"
              min={gapMin}
              max={10}
              step={0.05}
              value={gapMax}
              unit="eV"
              change={(v) => {
                hi(v)
                reset()
              }}
            />
            <Range
              label="Direct − fundamental"
              min={0}
              max={1000}
              step={5}
              value={direct}
              unit="meV"
              change={(v) => {
                setDirect(v)
                reset()
              }}
            />
            {mode !== 1 && (
              <Range
                label="Maximum hull"
                min={0}
                max={300}
                step={5}
                value={hull}
                unit="meV/atom"
                change={(v) => {
                  adjust(v)
                  reset()
                }}
              />
            )}
          </div>
        </fieldset>
        {mode === 0 ? (
          <p>
            {fmt(links.length)} pairs share a unique reduced formula and space
            group in each database, with OptB88vdW and mBJ gaps ≥0.1 eV. Close
            matches also pass symmetric structure matching without rescaling and
            a 10% per-atom volume check. All three gaps must pass. The hull
            filter uses Alexandria and the independently reconstructed JARVIS
            value.
          </p>
        ) : mode === 1 ? (
          <p>
            {fmt(pop.portable)} entries with PBE gap ≥0.1 eV, direct gap ≥
            fundamental gap and exactly zero reported hull. Sorted by PBE gap.
          </p>
        ) : (
          <button
            className="sp-action"
            disabled={working}
            onClick={() => run(0)}
          >
            {working ? 'Searching…' : 'Search all ' + fmt(pop.rows)}
          </button>
        )}
        {local && (
          <details>
            <summary>How the filters affected this collection</summary>
            <p>
              {fmt(local.audit.matches)} calculations across{' '}
              {fmt(local.audit.compositions)} reduced compositions remain.
              Starting count is {fmt(local.audit.total)}. Each calculation is
              counted at the first filter it fails.
            </p>
            <StudyTable name="Crystal filter counts">
              <table>
                <thead>
                  <tr>
                    <th>Filter</th>
                    <th>Excluded here</th>
                    <th>Remaining</th>
                  </tr>
                </thead>
                <tbody>
                  {local.audit.stages.map((stage) => (
                    <tr key={stage.key}>
                      <td>{stage.label}</td>
                      <td>{fmt(stage.excluded)}</td>
                      <td>{fmt(stage.remaining)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </StudyTable>
            <p className="sp-note">
              Export all matches saves every matching calculation in this
              collection, including all pages, with the filters, counts and
              source information.
            </p>
          </details>
        )}
        {source && (
          <details>
            <summary>How sensitive is this screen to the cutoffs?</summary>
            {sensitivity ? (
              <ScreenSensitivity
                report={sensitivity}
                download={() => exportScreen(true, sensitivity)}
              />
            ) : (
              <>
                <p>
                  Test each available slider one step above and below its
                  current value without changing your selection.
                </p>
                <button
                  className="sp-action"
                  onClick={() => compare(screenSensitivity(source, filters, q))}
                >
                  Compare one-step changes
                </button>
              </>
            )}
          </details>
        )}
        {mode === 2 && remote && (
          <p className="sp-note">
            Export page saves the current server response only.{' '}
            {remote.more
              ? disabled
                ? 'More matches exist beyond the paging limit. Narrow the search.'
                : 'More matches are available.'
              : 'End of results.'}
          </p>
        )}
        {mode === 2 && active && (
          <details>
            <summary>Reproduce all matches locally</summary>
            <p>
              Save this result with Export page. If you have a local copy of the
              same Alexandria release, place the JSON in the SPECTRA repository
              root and run this command there.
            </p>
            <code>
              python -m research.screen_cohort SPECTRA-screen.json
              data-local/pbe/alexandria.sqlite cohort
            </code>
            <p className="sp-note">
              The command checks the saved page and writes every matching
              calculation to a new cohort folder, including earlier and later
              pages. It reads the local database without contacting the server.
              Add <code>--verify</code> to check the CSV and receipt again. Keep
              the original JSON for verification.
            </p>
            <p>To test one-step slider changes across the full index, run</p>
            <code>
              python -m research.screen_sensitivity SPECTRA-screen.json
              data-local/pbe/alexandria.sqlite
            </code>
          </details>
        )}
        {error && <p role="alert">{error}</p>}
      </section>
      {(mode !== 2 || remote) && (
        <section className="sp-panel">
          <div className="sp-row">
            <h3>
              {mode === 2 ? 'PBE matches' : fmt(results.length) + ' matches'}
            </h3>
            <span>
              {mode === 0 ? 'Smallest gap spread first' : 'Lowest gap first'}
            </span>
          </div>
          {active ? (
            <>
              <div className="sp-stats">
                <Stat
                  label="Selected calculation"
                  value={active.formula}
                  detail={active.id + ' · SG ' + active.sg}
                />
                <Stat
                  label="PBE gap"
                  value={active.gap.toFixed(4) + ' eV'}
                  detail={'Direct ' + active.direct.toFixed(4) + ' eV'}
                />
                <Stat
                  label="PBE hull"
                  value={(1000 * active.hull).toFixed(2) + ' meV/atom'}
                  detail={'Shard ' + active.shard + ' · row ' + active.ordinal}
                />
              </div>
              {'jid' in active && (
                <p>
                  {active.jid} · {geometry[active.id]?.geometry} geometry ·
                  volume ratio {geometry[active.id]?.volume_ratio.toFixed(3)} ·
                  Reconstructed hull {(1000 * active.reconstructed).toFixed(2)}{' '}
                  meV/atom. Published field {active.current} in the later
                  release, {active.prior ?? 'absent'} in the earlier one.
                  Inspect release sensitivity in the audit tab.
                </p>
              )}
              <FamilyDetails
                key={mode + active.id}
                mounted={mode === 2}
                {...comparison}
                active={active}
                full={full}
                fetcher={fetcher}
                catalog={catalog}
                filters={filters}
              />
              <details>
                <summary>Recover the selected geometry</summary>
                <p>
                  Use the repository extractor to verify the source archive and
                  write a POSCAR. The selected ID must match the indicated row.
                </p>
                <code>
                  python -m research.extract cache {active.id} --position{' '}
                  {active.shard} {active.ordinal} &gt; {active.id}.vasp
                </code>
              </details>
              <div className="sp-scroll">
                <table>
                  <thead>
                    <tr>
                      <th>Material</th>
                      <th>SG</th>
                      <th>PBE (eV)</th>
                      <th>Direct (eV)</th>
                      {mode === 0 ? (
                        <>
                          <th>Opt (eV)</th>
                          <th>mBJ (eV)</th>
                          <th>Spread (eV)</th>
                        </>
                      ) : (
                        <>
                          <th>Hull (meV/atom)</th>
                          <th>Formation (eV/atom)</th>
                        </>
                      )}
                    </tr>
                  </thead>
                  <tbody>
                    {rows.map((r, i) => (
                      <tr data-on={pick === i} key={r.id}>
                        <td>
                          <button className="sp-link" onClick={() => select(i)}>
                            {r.formula}
                          </button>
                        </td>
                        <td>{r.sg}</td>
                        <td>{r.gap}</td>
                        <td>{r.direct}</td>
                        {'jid' in r ? (
                          <>
                            <td>{r.opt}</td>
                            <td>{r.mbj}</td>
                            <td>{spread(r).toFixed(3)}</td>
                          </>
                        ) : (
                          <>
                            <td>{(1000 * r.hull).toFixed(3)}</td>
                            <td>{r.formation ?? '—'}</td>
                          </>
                        )}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <div className="sp-row">
                <button
                  disabled={!pg || working}
                  className="sp-link"
                  onClick={() =>
                    mode === 2
                      ? run(pg - 1)
                      : (notice(''), page(pg - 1), select(0))
                  }
                >
                  ← Previous
                </button>
                <span>Page {pg + 1}</span>
                <button
                  disabled={disabled || working}
                  className="sp-link"
                  onClick={() =>
                    mode === 2
                      ? run(pg + 1)
                      : (notice(''), page(pg + 1), select(0))
                  }
                >
                  Next →
                </button>
              </div>
            </>
          ) : (
            <p role="status">
              No results within these bounds. Check the chemical symbol or widen
              the gap window.
            </p>
          )}
        </section>
      )}
      <FamilyPopulation {...comparison} catalog={catalog} />
      <p className="sp-note">
        Adapted from{' '}
        <Reference href="https://doi.org/10.1088/2515-7639/ae6620">
          Alexandria PBE, Cavignac et al.
        </Reference>{' '}
        ·{' '}
        <Reference href="https://creativecommons.org/licenses/by/4.0/">
          CC BY 4.0
        </Reference>{' '}
        and{' '}
        <Reference href="https://doi.org/10.6084/m9.figshare.6815699.v11">
          JARVIS-DFT
        </Reference>
        . Computed gaps cannot establish optical activity or manufacturability.
      </p>
    </>
  )
}
