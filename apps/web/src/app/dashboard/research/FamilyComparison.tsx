import React, { useMemo, useState } from 'react'
import { StudyTable, useStudyWidth } from './StudyViewport'
import { Export, fmt, pct, save, Stat } from './common'
import {
  alternatives,
  comparePhases,
  compareCohorts,
  fromIndex,
  population,
  spreadExamples,
  type Bounds,
  type Phase,
  type FamilyCatalog,
  type FamilyStudy,
} from './families'

interface Settings {
  study: FamilyStudy
  energy: number
  change: (value: number) => void
  credit: string
}
function Window({ study, energy, change }: Settings) {
  return (
    <label>
      Formation energy window
      <select value={energy} onChange={(e) => change(+e.target.value)}>
        {study.windows.map((n) => (
          <option key={n} value={n}>
            {n} meV/atom
          </option>
        ))}
      </select>
    </label>
  )
}
const number = (x: number | null, d = 4) => (x === null ? '—' : x.toFixed(d))
const ratio = (n: number, d: number) => (d ? pct(n / d, 1) : '—')
const note =
  'Energy is measured above the lowest reported PBE formation energy for the same reduced composition. A calculation is one row. Similar or duplicate structures may appear under different IDs.'

export function FamilyDetails(
  props: Settings & {
    active: Pick<
      Phase,
      'id' | 'sg' | 'gap' | 'shard' | 'ordinal' | 'sha256'
    > & { composition: string; formula: string }
    mounted: boolean
    catalog: FamilyCatalog
    full: boolean
    fetcher: (url: string, body?: unknown) => Promise<unknown>
    filters: Bounds
  },
) {
  const { active, catalog, full, fetcher, filters, credit, energy } = props
  const [remote, setRemote] = useState<Phase[] | null>(null),
    [busy, setBusy] = useState(false),
    [error, report] = useState('')
  const [expanded, expand] = useState(false),
    [only, restrict] = useState(false)
  const { ref, width } = useStudyWidth(630)
  const [focus, pick] = useState(active.id)
  const rows =
    remote ?? (props.mounted ? [] : alternatives(catalog, active.composition))
  async function load() {
    setBusy(true)
    report('')
    try {
      const response = await fetcher(
        '/record/' + encodeURIComponent(active.id) + '/family',
      )
      setRemote(fromIndex(response, active.id, active.composition, active))
    } catch (e) {
      report(e instanceof Error ? e.message : 'Comparison unavailable.')
    } finally {
      setBusy(false)
    }
  }
  const result = comparePhases(rows, energy, filters)
  const selected = result.records.find((r) => r.id === active.id)
  const detail = result.records.find((r) => r.id === focus) ?? selected
  const points = result.records.filter((r) => r.inside && r.gap !== null)
  const top = Math.max(0.1, ...points.map((r) => r.gap!)) * 1.08
  const x = (n: number) => 49 + (n / Math.max(energy, 1)) * (width - 80),
    y = (v: number) => 207 - (175 * v) / top
  function download() {
    save(
      'SPECTRA-' + active.id + '-alternatives.json',
      JSON.stringify(
        {
          credit,
          description: note,
          collection: remote
            ? 'Mounted Alexandria index'
            : 'PBE alternatives of linked compositions',
          reference: active.id,
          composition: active.composition,
          inspected: focus,
          database: remote ? undefined : catalog.database,
          provenance: remote
            ? 'Each file and SHA-256 comes from the mounted source table. Shard and ordinal start at zero.'
            : 'Bundled database SHA-256. Shard and ordinal start at zero.',
          sourceCode: remote ? undefined : catalog.script,
          units: {
            gap: 'eV',
            direct: 'eV',
            formation: 'eV/atom',
            hull: 'eV/atom',
            relative: 'meV/atom',
            window: 'meV/atom',
          },
          filters,
          predicate:
            'PBE gap, nonnegative published hull, direct gap margin and optional space group. Match is null for incomplete rows.',
          result,
        },
        null,
        2,
      ),
      'application/json',
    )
  }
  return (
    <details open={expanded} onToggle={(e) => expand(e.currentTarget.open)}>
      <summary>
        Compare structures for {active.formula}
        {rows.length ? ' · ' + fmt(rows.length) + ' calculations' : ''}
      </summary>
      {expanded &&
        (rows.length === 0 ? (
          <div>
            {full ? (
              <button className="sp-link" disabled={busy} onClick={load}>
                {busy
                  ? 'Loading calculations…'
                  : 'Load alternatives from full index'}
              </button>
            ) : (
              <p>
                This composition is outside the bundled set. Open the signed-in
                Studio with the full index mounted to compare its other
                calculations.
              </p>
            )}
            {error && <p role="alert">{error}</p>}
          </div>
        ) : !selected || selected.gap !== active.gap || !detail ? (
          <p role="alert">
            The selected calculation does not match the comparison data.
          </p>
        ) : (
          <>
            <div className="sp-row">
              <Window {...props} />
              <Export label="Export structure comparison" action={download} />
            </div>
            <p>
              Compare Alexandria calculations with the same element ratios,
              including rows outside the search. {note}
            </p>
            <div className="sp-stats">
              <Stat
                label="In energy window"
                value={result.considered + ' / ' + rows.length}
                detail={'Minimum ' + number(result.ref, 5) + ' eV/atom'}
              />
              <Stat
                label="PBE gap spread"
                value={
                  result.spread === null ? '—' : number(result.spread) + ' eV'
                }
                detail={result.observed + ' reported gaps'}
              />
              <Stat
                label="Pass PBE filters"
                value={result.matches + ' / ' + result.assessed}
                detail="Inside window · complete fields"
              />
            </div>
            {!selected.inside && (
              <p className="sp-warning">
                The chosen calculation {active.id}{' '}
                {selected.relative === null
                  ? 'has no formation energy.'
                  : 'lies ' +
                    number(selected.relative, 2) +
                    ' meV/atom above the minimum, outside this window.'}
              </p>
            )}
            <div className="sp-layout">
              <div>
                {points.length > 0 ? (
                  <svg
                    ref={ref}
                    className="sp-chart sp-study-plot"
                    viewBox={`0 0 ${width} 263`}
                    role="img"
                    aria-label="PBE gap against relative formation energy for calculations within the chosen energy window"
                  >
                    {[0, 0.25, 0.5, 0.75, 1].map((z) => (
                      <g key={z}>
                        <line
                          x1={49}
                          x2={width - 31}
                          y1={y(top * z)}
                          y2={y(top * z)}
                          stroke="#dbe5ea"
                        />
                        <text x="41" y={y(top * z) + 4} textAnchor="end">
                          {number(top * z, 2)}
                        </text>
                        {(energy > 0 || z === 0) && (
                          <text x={x(energy * z)} y="228" textAnchor="middle">
                            {+(energy * z).toFixed(2)}
                          </text>
                        )}
                      </g>
                    ))}
                    <text x="49" y="17">
                      PBE gap (eV)
                    </text>
                    <text x={width / 2 + 9} y="251" textAnchor="middle">
                      Above minimum (meV/atom)
                    </text>
                    {points.map((r) => (
                      <circle
                        key={r.id}
                        cx={x(r.relative!)}
                        cy={y(r.gap!)}
                        r={r.id === focus ? 6 : 4}
                        fill={
                          r.match === true
                            ? '#006d65'
                            : r.match === false
                              ? '#ab5016'
                              : '#7e8b98'
                        }
                        opacity=".9"
                        style={{ cursor: 'pointer' }}
                        onClick={() => pick(r.id)}
                      >
                        <title>
                          {r.id} · SG {r.sg} · {number(r.gap)} eV
                        </title>
                      </circle>
                    ))}
                    {detail.inside && detail.gap !== null && (
                      <circle
                        cx={x(detail.relative!)}
                        cy={y(detail.gap)}
                        r="9"
                        stroke="#113651"
                        fill="none"
                        strokeWidth={2}
                        pointerEvents="none"
                      />
                    )}
                  </svg>
                ) : (
                  <p>There are no calculated gaps to plot in this window.</p>
                )}
              </div>
              <div>
                <h3>{detail.id}</h3>
                <p>
                  SG {detail.sg} · {number(detail.gap)} eV gap ·{' '}
                  {number(detail.direct)} eV direct
                </p>
                <p>
                  Relative energy {number(detail.relative, 2)} meV/atom ·{' '}
                  {detail.inside ? 'in window' : 'outside window'}
                </p>
                <p>
                  Shard {detail.shard} · row {detail.ordinal}
                </p>
                <button className="sp-link" onClick={() => pick(active.id)}>
                  Return to selected calculation
                </button>
              </div>
            </div>
            <p className="sp-note">
              Teal points pass the space-group, PBE gap, hull and direct margin
              filters above. Orange points miss at least one bound. Gray
              indicates incomplete data. Geometry and JARVIS criteria apply only
              in the paired search. The window compares formation energies
              within a composition and does not measure distance to the convex
              hull.
            </p>
            <label>
              <input
                type="checkbox"
                checked={only}
                onChange={(e) => restrict(e.target.checked)}
              />{' '}
              Show only rows inside the energy window
            </label>
            <StudyTable name="Structure calculations">
              <table>
                <thead>
                  <tr>
                    <th>Inspect</th>
                    <th>SG</th>
                    <th>Above min (meV/atom)</th>
                    <th>Gap (eV)</th>
                    <th>Direct (eV)</th>
                    <th>Hull (meV/atom)</th>
                    <th>In window</th>
                    <th>PBE filters</th>
                  </tr>
                </thead>
                <tbody>
                  {result.records
                    .filter((r) => !only || r.inside)
                    .map((r) => (
                      <tr key={r.id} data-on={r.id === focus}>
                        <td>
                          <button
                            className="sp-link"
                            onClick={() => pick(r.id)}
                          >
                            {r.id}
                          </button>
                        </td>
                        <td>{r.sg}</td>
                        <td>{number(r.relative, 2)}</td>
                        <td>{number(r.gap)}</td>
                        <td>{number(r.direct)}</td>
                        <td>
                          {r.hull === null ? '—' : number(r.hull * 1000, 2)}
                        </td>
                        <td>{r.inside ? 'Yes' : 'No'}</td>
                        <td>
                          {r.match === null
                            ? 'Unknown'
                            : r.match
                              ? 'Pass'
                              : 'Miss'}
                        </td>
                      </tr>
                    ))}
                </tbody>
              </table>
            </StudyTable>
          </>
        ))}
    </details>
  )
}

export function FamilyPopulation(props: Settings & { catalog: FamilyCatalog }) {
  const { study, energy, change, credit } = props
  const [bin, select] = useState(-1),
    [threshold, setThreshold] = useState(0.5)
  const [focus, pick] = useState('')
  const [sameGroup, restrictGroup] = useState(false)
  const [positiveOnly, requirePositive] = useState(false)
  const cohorts = compareCohorts(
    study,
    energy,
    threshold,
    bin,
    positiveOnly,
    sameGroup,
  )
  const percent = (value: number | null) =>
    value === null ? '—' : pct(value, 2)
  const { catalog } = props
  const ranked = useMemo(
    () => spreadExamples(catalog, energy, threshold, bin, sameGroup),
    [catalog, energy, threshold, bin, sameGroup],
  )
  const example = ranked.find((v) => v.key === focus) ?? ranked[0]
  const members = example ? alternatives(catalog, example.key) : []
  const base = members[0]?.formation
  const all = population(study, 'all', bin, threshold),
    linked = population(study, 'linked', bin, threshold)
  const i = study.windows.indexOf(energy)
  const a = all.series[i],
    b = linked.series[i]
  function download() {
    save(
      'SPECTRA-composition-study.json',
      JSON.stringify(
        {
          credit,
          description: note,
          energy,
          cohortComparison: {
            rule: 'Unlinked = full minus linked. Standardized rates use pooled eligible composition weights only in element-count bins represented on both sides. Difference is linked minus unlinked, as a fraction.',
            ...cohorts,
          },
          examples: ranked,
          exampleScope: sameGroup ? 'within-space-group' : 'all-space-groups',
          exampleRule: sameGroup
            ? 'Largest gap range within a single space group per composition. Ties favor the smaller group number. Energy is relative to the entire composition. Count includes usable rows in the winning group.'
            : 'Largest gap range across all usable rows for each composition.',
          selectedComposition: example?.key ?? null,
          selectedRecords: members,
          catalogScript: catalog.script,
          all,
          linked,
          database: study.database,
          script: study.script,
          links: study.links,
          units: {
            energy: 'meV/atom',
            spread: 'eV',
            low: 'eV',
            high: 'eV',
            gap: 'eV',
            direct: 'eV',
            hull: 'eV/atom',
            formation: 'eV/atom',
            window: 'meV/atom',
          },
          denominator:
            'Reduced compositions with at least two reported gaps and formation energies inside each window. Positive means at least one gap of 0.1 eV or more.',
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
          <h3>How often does the gap change at fixed composition?</h3>
          <p>
            Compare the full PBE release with compositions linked to JARVIS.
            Each composition counts once. This study is independent of the
            search filters.
          </p>
        </div>
        <Export label="Export composition study" action={download} />
      </div>
      <div className="sp-fields">
        <Window {...props} />
        <label>
          Minimum gap spread
          <select
            value={threshold}
            onChange={(e) => setThreshold(+e.target.value)}
          >
            {study.spreads.map((v) => (
              <option key={v} value={v}>
                {v} eV
              </option>
            ))}
          </select>
        </label>
        <label>
          Elements in composition
          <select value={bin} onChange={(e) => select(+e.target.value)}>
            <option value={-1}>All counts</option>
            {study.bins.map((b, i) => (
              <option key={b} value={i}>
                {b}
              </option>
            ))}
          </select>
        </label>
      </div>
      <div className="sp-stats">
        <Stat
          label="Full index"
          value={ratio(a.changed, a.compared)}
          detail={fmt(a.changed) + ' of ' + fmt(a.compared) + ' comparable'}
        />
        <Stat
          label="Linked subset"
          value={ratio(b.changed, b.compared)}
          detail={fmt(b.changed) + ' of ' + fmt(b.compared) + ' comparable'}
        />
        <Stat
          label="Also within one space group"
          value={fmt(a.sameGroup)}
          detail={
            'Of ' + fmt(a.changed) + ' in the full index meeting the spread'
          }
        />
      </div>
      <p>
        At {energy} meV/atom, {fmt(a.compared)} of {fmt(all.compositions)}{' '}
        compositions in the full group have at least two usable calculations in
        range. Of these, {fmt(a.crosses)} have gaps on both sides of the 0.1 eV
        cutoff.
      </p>
      <p>
        <strong>What if at least one gap must reach 0.1 eV?</strong> With that
        additional filter, {fmt(a.changed)} of {fmt(a.positive)} comparable
        compositions in the full index ({ratio(a.changed, a.positive)}) and{' '}
        {fmt(b.changed)} of {fmt(b.positive)} in the linked subset (
        {ratio(b.changed, b.positive)}) meet the spread threshold. The linked
        subset was selected using properties that include gap size. This filter
        accounts for only one difference between the groups.
      </p>
      <StudyTable name="Composition statistics">
        <table>
          <thead>
            <tr>
              <th>Window (meV/atom)</th>
              <th>Comparable</th>
              <th>Spread ≥ {threshold} eV</th>
              <th>Share</th>
              <th>Within same SG</th>
              <th>Linked subset</th>
            </tr>
          </thead>
          <tbody>
            {all.series.map((v, j) => (
              <tr key={v.window} data-on={j === i}>
                <td>
                  <button className="sp-link" onClick={() => change(v.window)}>
                    {v.window} meV/atom
                  </button>
                </td>
                <td>{fmt(v.compared)}</td>
                <td>{fmt(v.changed)}</td>
                <td>{ratio(v.changed, v.compared)}</td>
                <td>{fmt(v.sameGroup)}</td>
                <td>
                  {fmt(linked.series[j].changed)} /{' '}
                  {fmt(linked.series[j].compared)} ·{' '}
                  {ratio(linked.series[j].changed, linked.series[j].compared)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </StudyTable>
      <h3>Linked versus unlinked compositions</h3>
      <p>
        The full index includes the linked subset. Here each composition belongs
        to one side only. Compare the share meeting the {threshold} eV threshold
        at {energy} meV/atom after giving both sides the same mix of element
        counts.
      </p>
      <label>
        <input
          type="checkbox"
          checked={positiveOnly}
          onChange={(e) => requirePositive(e.target.checked)}
        />
        Require at least one gap ≥ 0.1 eV in both cohorts
      </label>
      <label>
        <input
          type="checkbox"
          checked={sameGroup}
          onChange={(e) => restrictGroup(e.target.checked)}
        />
        Compare gaps within the same space group
      </label>
      <StudyTable name="Disjoint composition cohorts">
        <table>
          <thead>
            <tr>
              <th>Elements</th>
              <th>Linked</th>
              <th>Unlinked</th>
              <th>Pooled weight</th>
            </tr>
          </thead>
          <tbody>
            {cohorts.strata.map((g) => (
              <tr key={g.elements}>
                <td>{g.elements}</td>
                {[g.linked, g.unlinked].map((v, j) => (
                  <td key={j}>
                    {fmt(v.changed)} / {fmt(v.n)} · {percent(v.rate)}
                  </td>
                ))}
                <td>{g.pooled ? percent(g.weight) : 'Excluded'}</td>
              </tr>
            ))}
            <tr>
              <th>Observed share</th>
              <td>{percent(cohorts.linked.rate)}</td>
              <td>{percent(cohorts.unlinked.rate)}</td>
              <td>—</td>
            </tr>
            <tr>
              <th>Standardized share</th>
              <td>{percent(cohorts.linked.standardized)}</td>
              <td>{percent(cohorts.unlinked.standardized)}</td>
              <td>{fmt(cohorts.support)} eligible</td>
            </tr>
          </tbody>
        </table>
      </StudyTable>
      <p>
        {cohorts.difference === null
          ? 'No element-count group has eligible compositions on both sides.'
          : 'Standardized difference (linked minus unlinked) is ' +
            (cohorts.difference * 100).toFixed(2) +
            ' percentage points.'}{' '}
        Groups missing from either side are excluded from standardization,
        removing {fmt(cohorts.linked.excluded)} linked and{' '}
        {fmt(cohorts.unlinked.excluded)} unlinked compositions.
      </p>
      <p className="sp-note">
        Weights use the combined eligible counts in the selected element groups.
        This accounts for element count only. Linkage also depends on gap and
        structure criteria. The positive-gap filter changes denominators only
        because all available spread thresholds are at least 0.1 eV.
      </p>
      <h3>Linked examples by gap spread</h3>
      {sameGroup && (
        <p>
          Each composition contributes its largest spread within one space
          group. The energy window still starts at the minimum across all
          groups. A shared group number does not establish identical structures.
        </p>
      )}
      {example ? (
        <>
          <p>
            Explore all {fmt(ranked.length)} qualifying compositions, ranked by
            largest gap spread. These comparisons include calculations outside
            the search filters.
          </p>
          <label>
            Ranked composition
            <select value={example.key} onChange={(e) => pick(e.target.value)}>
              {ranked.map((r, j) => (
                <option key={r.key} value={r.key}>
                  {j + 1}. {r.key} · {r.spread.toFixed(4)} eV
                </option>
              ))}
            </select>
          </label>
          <p>
            {example.key} has {members.length} calculations. {example.count}{' '}
            have gaps in the energy window
            {sameGroup ? ' in SG ' + example.group : ''}. Their gaps range from{' '}
            {example.low.toFixed(4)} to {example.high.toFixed(4)} eV.
          </p>
          <StudyTable name="Ranked composition records">
            <table>
              <thead>
                <tr>
                  <th>Alexandria ID</th>
                  <th>In window</th>
                  <th>Above min (meV/atom)</th>
                  <th>SG</th>
                  <th>Gap (eV)</th>
                  <th>Direct (eV)</th>
                  <th>Shard / row</th>
                </tr>
              </thead>
              <tbody>
                {members.map((r) => {
                  const delta =
                    base == null || r.formation == null
                      ? null
                      : 1000 * (r.formation - base)
                  const inside = delta !== null && delta <= energy + 1e-9
                  return (
                    <tr key={r.id} data-on={inside}>
                      <td>
                        {r.id}
                        {r.id === example.lowId
                          ? ' · Low gap'
                          : r.id === example.highId
                            ? ' · High gap'
                            : ''}
                      </td>
                      <td>{inside ? 'Yes' : 'No'}</td>
                      <td>{number(delta, 3)}</td>
                      <td>{r.sg}</td>
                      <td>{number(r.gap)}</td>
                      <td>{number(r.direct)}</td>
                      <td>
                        {r.shard} / {r.ordinal}
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </StudyTable>
        </>
      ) : (
        <p>
          No linked composition meets these bounds. Widen the window or reduce
          the threshold.
        </p>
      )}
      <details>
        <summary>Coverage and interpretation</summary>
        <p>
          {note} The window includes its upper bound. A gap spread is the
          largest gap minus the smallest in that window. The same-group count
          requires the threshold to be met by at least one pair sharing a
          space-group number. That number alone cannot identify the structure.
        </p>
        <p>
          The selected group has {fmt(all.records)} PBE records, including{' '}
          {fmt(all.missing)} missing a gap or formation energy. Any reported
          formation energy can anchor the minimum. Only rows with both fields
          enter the gap comparison. The linked subset uses the same PBE
          calculations for {fmt(linked.compositions)} compositions represented
          among the cross-database pairs. It is a selected subset of the full
          index. Neither rate estimates the frequency of experimentally
          accessible phases.
        </p>
      </details>
    </section>
  )
}
