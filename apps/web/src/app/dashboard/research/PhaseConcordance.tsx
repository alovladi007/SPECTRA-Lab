import React, { useEffect, useMemo, useState } from 'react'
import { loadTab, type Load } from './loadTab'
import { Export, fmt, pct, save, Stat } from './common'
import { StudyTable, useStudyWidth } from './StudyViewport'
import {
  credit,
  grades,
  join,
  packet,
  primary,
  select,
  separations,
  summary,
  windows,
  type Family,
  type Pair,
  type Settings,
  type Source,
} from './gapOrderModel'

const methods = {
  gap: 'Alexandria PBE',
  opt: 'JARVIS optB88-vdW',
  mbj: 'JARVIS mBJ',
}
const contrast = (r: Pair, k: keyof typeof methods) => r.high[k] - r.low[k]
const rate = (v: number | null) => (v === null ? '—' : pct(v))
const ci = (a: number[] | undefined) =>
  a ? rate(a[0]) + ' to ' + rate(a[1]) : 'Unavailable'
const signed = (v: number) => (v > 0 ? '+' : '') + v.toFixed(4)
const label = (v: number) => (v > 0 ? 'Same order' : v < 0 ? 'Reversed' : 'Tie')
const reversal = (r: Pair) => contrast(r, 'opt') < 0 || contrast(r, 'mbj') < 0

export function PhaseConcordance({ fetcher }: { fetcher: Load }) {
  const [families, set] = useState<Family[] | null>(null)
  const [error, fail] = useState(false),
    [attempt, retry] = useState(0)
  useEffect(() => {
    const controller = new AbortController()
    const { signal } = controller
    set(null)
    fail(false)
    loadTab(['links', 'geometry', 'families'], fetcher, signal)
      .then((records) => {
        if (!signal.aborted) set(join(records as unknown as Source))
      })
      .catch(() => {
        if (!signal.aborted) {
          controller.abort()
          fail(true)
        }
      })
    return () => controller.abort()
  }, [fetcher, attempt])
  if (error)
    return (
      <section className="sp-panel">
        <p role="alert">The source records could not be loaded or verified.</p>
        <button className="sp-action" onClick={() => retry((n) => n + 1)}>
          Retry source comparison
        </button>
      </section>
    )
  if (!families)
    return <p role="status">Checking linked calculations and family minima…</p>
  return <Comparison families={families} />
}

function Plot({
  pairs,
  selected,
  pick,
}: {
  pairs: Pair[]
  selected: Pair
  pick: (key: string) => void
}) {
  const { ref, width } = useStudyWidth(750)
  const changes = pairs.map((r) => contrast(r, 'opt'))
  const xMax = Math.max(
    1,
    Math.ceil(Math.max(...pairs.map((r) => contrast(r, 'gap')))),
  )
  const yMin = Math.min(-0.5, Math.floor(Math.min(...changes) * 2) / 2)
  const yMax = Math.max(1, Math.ceil(Math.max(...changes)))
  const x = (v: number) => 36 + ((width - 53) * v) / xMax
  const y = (v: number) => 218 - (195 * (v - yMin)) / (yMax - yMin)
  const lineEnd = Math.min(xMax, yMax)
  return (
    <>
      <svg
        ref={ref}
        style={{ width: '100%', maxWidth: 750, display: 'block' }}
        viewBox={'0 0 ' + width + ' 263'}
        role="img"
        aria-label="Signed optB88-vdW contrast against PBE separation. Points below zero reverse the order. Select any composition from the list below."
      >
        <text x={36} y={12} fontSize={11} fill="#496074">
          optB88-vdW change (eV)
        </text>
        <rect
          x={x(0)}
          y={y(0)}
          width={x(xMax) - x(0)}
          height={y(yMin) - y(0)}
          fill="#fff1e8"
        />
        {[yMin, 0, yMax / 2, yMax].map((v) => (
          <g key={v}>
            <line
              x1={x(0)}
              x2={x(xMax)}
              y1={y(v)}
              y2={y(v)}
              stroke={v === 0 ? '#536f83' : '#dbe4e9'}
            />
            <text
              x={29}
              y={y(v) + 3}
              fontSize={10}
              textAnchor="end"
              fill="#496074"
            >
              {v}
            </text>
          </g>
        ))}
        {[0, 0.25, 0.5, 0.75, 1].map((q) => (
          <g key={q}>
            <line
              x1={x(q * xMax)}
              x2={x(q * xMax)}
              y1={y(yMin)}
              y2={y(yMax)}
              stroke="#dbe4e9"
            />
            <text
              x={x(q * xMax)}
              y={235}
              textAnchor="middle"
              fontSize={10}
              fill="#496074"
            >
              {q * xMax}
            </text>
          </g>
        ))}
        <line
          x1={x(0)}
          y1={y(0)}
          x2={x(lineEnd)}
          y2={y(lineEnd)}
          stroke="#536f83"
          strokeDasharray="4 4"
        />
        {pairs.map((r) => (
          <circle
            key={r.key}
            cx={x(contrast(r, 'gap'))}
            cy={y(contrast(r, 'opt'))}
            r={3.2}
            style={{ cursor: 'pointer' }}
            onClick={() => pick(r.key)}
            fill={contrast(r, 'opt') < 0 ? '#b34d14' : '#00756c'}
            opacity={0.72}
          >
            <title>
              {r.key} · {signed(contrast(r, 'opt'))} eV
            </title>
          </circle>
        ))}
        <circle
          cx={x(contrast(selected, 'gap'))}
          cy={y(contrast(selected, 'opt'))}
          r={6}
          fill="none"
          stroke="#112942"
          strokeWidth={2}
          pointerEvents="none"
        />
        <text
          x={x(xMax / 2)}
          y={256}
          textAnchor="middle"
          fontSize={11}
          fill="#496074"
        >
          PBE separation (eV)
        </text>
      </svg>
      <p className="sp-note">
        Each point represents one composition. The dashed line marks equal
        changes. Points below zero reverse the order. The ring marks the
        selected pair.
      </p>
    </>
  )
}

function Comparison({ families }: { families: Family[] }) {
  const [settings, change] = useState<Settings>(primary)
  const [key, pick] = useState('')
  const pairs = useMemo(() => select(families, settings), [families, settings])
  const results = useMemo(() => summary(pairs), [pairs])
  const u = results.uncertainty
  const selected =
    pairs.find((p) => p.key === key) ?? pairs.find(reversal) ?? pairs[0]
  const original =
    settings.grade === primary.grade &&
    settings.separation === primary.separation &&
    settings.window === primary.window
  const reset = (s: Settings) => {
    change(s)
    pick('')
  }
  function download() {
    save(
      'SPECTRA-gap-order.json',
      JSON.stringify(packet(settings, pairs, selected?.key ?? null), null, 2),
      'application/json',
    )
  }
  return (
    <>
      <div className="sp-heading">
        <div>
          <h2>Gap ordering</h2>
          <p>
            For the same composition, do Alexandria and JARVIS agree on which
            structure has the larger band gap?
          </p>
        </div>
        <Export label="Export gap comparison" action={download} />
      </div>
      <section className="sp-panel">
        <div className="sp-row">
          <h3>{original ? 'Primary comparison' : 'Exploratory comparison'}</h3>
          <button className="sp-action" onClick={() => reset(primary)}>
            Restore primary settings
          </button>
        </div>
        <p>
          Start with 4,646 linked calculations. After filtering, choose the
          largest PBE gap difference within each composition. Order the two
          space groups from lower to higher PBE gap before checking JARVIS.
        </p>
        <div className="sp-fields">
          <label>
            Geometry agreement
            <select
              value={settings.grade}
              onChange={(e) =>
                reset({
                  ...settings,
                  grade: e.target.value as Settings['grade'],
                })
              }
            >
              {Object.entries(grades).map(([value, name]) => (
                <option key={value} value={value}>
                  {name}
                </option>
              ))}
            </select>
          </label>
          <label>
            Minimum PBE separation
            <select
              value={settings.separation}
              onChange={(e) =>
                reset({ ...settings, separation: +e.target.value })
              }
            >
              {separations.map((s) => (
                <option key={s} value={s}>
                  {s.toFixed(2)} eV
                </option>
              ))}
            </select>
          </label>
          <label>
            Formation window
            <select
              value={settings.window}
              onChange={(e) => reset({ ...settings, window: +e.target.value })}
            >
              {windows.map((v) => (
                <option key={v} value={v}>
                  {v ? v + ' meV/atom' : 'Unrestricted'}
                </option>
              ))}
            </select>
          </label>
        </div>
        <p className="sp-note">
          A finite window requires both rows to lie within the limit above the
          lowest Alexandria formation energy, including calculations without a
          JARVIS link.
        </p>
        <div className="sp-stats" aria-live="polite">
          <Stat
            label="Paired compositions"
            value={fmt(results.n)}
            detail={fmt(results.systems) + ' element sets'}
          />
          <Stat
            label="optB88-vdW agreement"
            value={rate(results.opt.score)}
            detail={'95% interval · ' + ci(u?.opt)}
          />
          <Stat
            label="mBJ agreement"
            value={rate(results.mbj.score)}
            detail={'95% interval · ' + ci(u?.mbj)}
          />
        </div>
        <StudyTable name="Agreement by calculation method">
          <table>
            <thead>
              <tr>
                <th>Method</th>
                <th>Same order</th>
                <th>Reversed</th>
                <th>Tied</th>
                <th>Mean absolute error (eV)</th>
              </tr>
            </thead>
            <tbody>
              {(['opt', 'mbj'] as const).map((k) => (
                <tr key={k}>
                  <td>{methods[k]}</td>
                  <td>{results[k].same}</td>
                  <td>{results[k].reversed}</td>
                  <td>{results[k].tied}</td>
                  <td>{results[k].mae?.toFixed(4) ?? '—'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </StudyTable>
        <p>
          Agreement gives half credit for a tie. Error compares the signed gap
          change with the PBE change. Each composition counts once.
        </p>
        {u && results.mbj.score !== null && results.opt.score !== null ? (
          <p>
            The mBJ score minus the optB88-vdW score is{' '}
            {((results.mbj.score - results.opt.score) * 100).toFixed(2)}{' '}
            percentage points (95% interval {(100 * u.difference[0]).toFixed(2)}{' '}
            to {(100 * u.difference[1]).toFixed(2)}). The one-sided optB88-vdW
            randomization p-value is {u.tail.toFixed(4)} against a 50%
            orientation control.
          </p>
        ) : (
          <p>Intervals and the orientation test require ten element sets.</p>
        )}
        <p className="sp-note">
          Intervals use 2,000 resamples of whole element sets. The control
          randomly flips the order within each element set 4,999 times. Changing
          the filters after viewing outcomes is exploratory.
        </p>
      </section>
      {selected ? (
        <section className="sp-panel">
          <h3>Inspect a gap difference</h3>
          <Plot pairs={pairs} selected={selected} pick={pick} />
          <div className="sp-fields">
            <label>
              Linked composition
              <select
                value={selected.key}
                onChange={(e) => pick(e.target.value)}
              >
                {pairs.map((r) => (
                  <option key={r.key} value={r.key}>
                    {r.key}
                    {reversal(r) ? ' · reversal' : ''}
                  </option>
                ))}
              </select>
            </label>
          </div>
          <p>
            The initial selection highlights a reversal in either method when
            available. A positive change preserves the PBE order.
          </p>
          <StudyTable name="Selected gap differences">
            <table>
              <thead>
                <tr>
                  <th>Method</th>
                  <th>SG {selected.low.sg} (eV)</th>
                  <th>SG {selected.high.sg} (eV)</th>
                  <th>Change (eV)</th>
                  <th>Order</th>
                </tr>
              </thead>
              <tbody>
                {(['gap', 'opt', 'mbj'] as const).map((k) => (
                  <tr key={k}>
                    <td>{methods[k]}</td>
                    <td>{selected.low[k].toFixed(4)}</td>
                    <td>{selected.high[k].toFixed(4)}</td>
                    <td>{signed(contrast(selected, k))}</td>
                    <td>
                      {k === 'gap' ? 'Reference' : label(contrast(selected, k))}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </StudyTable>
          <StudyTable name="Linked source records">
            <table>
              <thead>
                <tr>
                  <th>Space group</th>
                  <th>Alexandria</th>
                  <th>Shard / row</th>
                  <th>JARVIS</th>
                  <th>Match</th>
                  <th>Above minimum (meV/atom)</th>
                </tr>
              </thead>
              <tbody>
                {[selected.low, selected.high].map((r) => (
                  <tr key={r.id}>
                    <td>{r.sg}</td>
                    <td>{r.id}</td>
                    <td>
                      {r.shard} / {r.ordinal}
                    </td>
                    <td>{r.jid}</td>
                    <td>{r.geometry}</td>
                    <td>
                      {r.formation === null || selected.minimum === null
                        ? '—'
                        : ((r.formation - selected.minimum) * 1000).toFixed(3)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </StudyTable>
        </section>
      ) : (
        <p role="status">No pair qualifies. Try a wider formation window.</p>
      )}
      <section className="sp-panel">
        <h3>Scope of the evidence</h3>
        <p>
          The crosswalk requires both JARVIS gaps to reach 0.1 eV and unique
          composition and space-group links. Unresolved geometries may describe
          different structures. Selecting PBE extremes can enlarge the apparent
          difference. Agreement between calculations cannot establish an
          experimental band gap or validate the near-direct conflict label.
        </p>
        <p className="sp-note">{credit}</p>
      </section>
    </>
  )
}
