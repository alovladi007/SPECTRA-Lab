import React, { useEffect, useMemo, useRef, useState } from 'react'
import {
  benchmark,
  fit,
  parseCSV,
  terms,
  type Mark,
  type SitePlan,
} from './wafer'
import {
  confirmWafers,
  lockAudit,
  serializePlan,
  type fixedAudit,
} from './waferAudit'
import { PlanDiagnostics } from './PlanDiagnostics'
import { WaferSiteReview } from './WaferSiteReview'
import { siteResiduals } from './waferResiduals'
import { checksum } from './fileDigest'
import { planNames } from './planComparison'
import { plans } from './waferStudy'
import { Export, save, Stat } from './common'
import { StudyTable } from './StudyViewport'

type Plan = ReturnType<typeof lockAudit>
type Result = ReturnType<typeof confirmWafers> & { source: string }
const nm = (n: number) => n.toFixed(4)
const errorText = (e: unknown) =>
  e instanceof Error ? e.message : 'Unable to read wafer data.'

export function WaferConfirmation({
  rows,
  report,
  budget,
  source,
  initialPlan,
}: {
  initialPlan?: Plan
  rows: Mark[]
  report: ReturnType<typeof fixedAudit>
  budget: number
  source: string
}) {
  const [strategy, choose] = useState<SitePlan>(
    initialPlan?.strategy ?? 'information',
  )
  const [target, change] = useState(String(initialPlan?.limit ?? 1))
  const [locked, lock] = useState<Plan | null>(initialPlan ?? null)
  const [batch, show] = useState<Result | null>(null)
  const [error, warn] = useState('')
  const [busy, reading] = useState(false)
  const [selected, inspect] = useState(1)
  const planText = useMemo(
    () => locked && serializePlan(source, rows, locked),
    [locked, rows, source],
  )
  const [proof, setProof] = useState<{ text: string; digest?: string }>()
  const digest = proof?.text === planText ? proof?.digest : undefined
  const pending =
    !!planText && !!globalThis.crypto?.subtle && proof?.text !== planText
  useEffect(() => {
    if (!planText || !globalThis.crypto?.subtle) return
    let active = true
    checksum(new TextEncoder().encode(planText).buffer)
      .then((value) => {
        if (active) setProof({ text: planText, digest: value })
      })
      .catch(() => {
        if (active) setProof({ text: planText })
      })
    return () => {
      active = false
    }
  }, [planText])
  const request = useRef(0)
  const profile = useMemo(() => batch && siteResiduals(batch), [batch])
  const focus = batch?.results[selected - 1]
  function reset() {
    request.current++
    reading(false)
    lock(null)
    setProof(undefined)
    show(null)
    warn('')
  }
  async function evaluate(plan: Plan, files?: File[]) {
    const token = ++request.current
    reading(true)
    warn('')
    try {
      const wafers: Mark[][] = []
      if (files) {
        if (files.length > 32) throw Error('Choose at most 32 files.')
        for (const [i, file] of files.entries()) {
          if (token !== request.current) return
          try {
            if (file.size > 300000) throw Error('Limit each file to 300 kB.')
            wafers.push(parseCSV(await file.text(), plan.radius))
          } catch (e) {
            throw Error('Wafer ' + (i + 1) + ' · ' + errorText(e))
          }
        }
      } else
        for (let seed = 414; seed <= 421; seed++) wafers.push(benchmark(seed))
      if (token !== request.current) return
      show({
        ...confirmWafers(plan, wafers, { fit }),
        source: files ? 'Imported CSV batch' : 'Simulation · seeds 414–421',
      })
      inspect(1)
    } catch (e) {
      if (token === request.current)
        warn(errorText(e) + (batch ? ' Previous confirmation retained.' : ''))
    } finally {
      if (token === request.current) reading(false)
    }
  }
  return (
    <section className="sp-panel">
      <div className="sp-heading">
        <div>
          <h3>Confirm a plan on later wafers</h3>
          <p>
            Use identical fit and audit locations on every wafer. Compare the
            original coefficients with a fresh fit at the selected marks.
          </p>
        </div>
        {batch && !busy && !pending && (
          <Export
            label="Export confirmation"
            action={() =>
              save(
                'SPECTRA-wafer-confirmation.json',
                JSON.stringify(
                  {
                    reference: source,
                    planSha256: digest,
                    units: {
                      positions: 'mm',
                      radius: 'mm',
                      vectors: 'nm',
                      coefficients: 'nm',
                      limit: 'nm',
                    },
                    coordinates: 'u = x/radius, v = y/radius',
                    terms: terms.slice(0, batch.protocol.frozen.x.length),
                    method:
                      'Exact x,y alignment. Each wafer lists training marks followed by reserved marks. Residual indices start at zero in these aligned rows. Residual = observed minus predicted. Change = refit RMS minus frozen RMS. Limit applies to refit RMS inclusive. Equal weight per wafer. Nearest-rank percentiles.',
                    ...batch,
                    siteResiduals: profile,
                  },
                  null,
                  2,
                ),
                'application/json',
              )
            }
          />
        )}
      </div>
      {!locked ? (
        <div className="sp-fields">
          <label>
            Plan to confirm
            <select
              value={strategy}
              onChange={(e) => choose(e.target.value as SitePlan)}
            >
              {plans.map((p) => (
                <option key={p} value={p}>
                  {planNames[p]}
                </option>
              ))}
            </select>
          </label>
          <label>
            Refit RMS limit (nm)
            <input
              type="number"
              min="0"
              step="any"
              value={target}
              onChange={(e) => change(e.target.value)}
            />
          </label>
          <button
            type="button"
            className="sp-action"
            onClick={() => {
              try {
                lock(lockAudit(rows, report, strategy, budget, Number(target)))
                warn('')
              } catch (e) {
                warn(errorText(e))
              }
            }}
          >
            Lock {budget} fit marks
          </button>
        </div>
      ) : (
        <>
          <p>
            {planNames[locked.strategy]} · {locked.budget} fit marks ·{' '}
            {locked.reserved.length} audit marks · {locked.radius * 2} mm ·
            split {locked.seed} · refit RMS ≤ {locked.limit} nm
          </p>
          <p className="sp-note">
            Use the original coordinate frame and CSV header. Include every
            listed position exactly once. Extra marks are ignored. File order
            determines wafer numbers. Files stay in this tab. Changing the
            reference, split, budget or model clears the confirmation.
          </p>
          <p className="sp-note">
            Save the locked plan before collecting later measurements. It
            includes the entire reference wafer and the chosen fit, audit and
            limit settings. Reopen it under Distortion model.
          </p>
          {pending && <p role="status">Computing the plan fingerprint…</p>}
          {!pending && !digest && (
            <p className="sp-note">
              This browser could not compute the plan fingerprint. You can still
              check the confirmation independently, but the export cannot be
              linked to a specific plan file.
            </p>
          )}
          {digest && (
            <p className="sp-note" style={{ overflowWrap: 'anywhere' }}>
              Plan SHA-256 · <code>{digest}</code>
            </p>
          )}
          <div className="sp-fields">
            {planText && (
              <Export
                label="Export locked plan"
                action={() =>
                  save('SPECTRA-wafer-plan.json', planText, 'application/json')
                }
              />
            )}
            <Export
              label="Export required marks"
              action={() =>
                save(
                  'SPECTRA-required-marks.csv',
                  [
                    'x_mm,y_mm,role',
                    ...locked.training.map((r) => [r.x, r.y, 'fit'].join(',')),
                    ...locked.reserved.map((r) =>
                      [r.x, r.y, 'audit'].join(','),
                    ),
                  ].join('\n') + '\n',
                  'text/csv',
                )
              }
            />
            <label>
              Later wafer CSVs
              <input
                type="file"
                multiple
                accept=".csv,text/csv"
                disabled={busy}
                onChange={(e) => {
                  const files = Array.from(e.target.files ?? [])
                  e.target.value = ''
                  if (files.length) void evaluate(locked, files)
                }}
              />
            </label>
            {source === 'Simulation · seed 413' && (
              <button
                type="button"
                className="sp-action"
                disabled={busy}
                onClick={() => void evaluate(locked)}
              >
                Try 8 simulated wafers
              </button>
            )}
            <button type="button" className="sp-link" onClick={reset}>
              Unlock and clear
            </button>
          </div>
          <PlanDiagnostics plan={locked} digest={digest} />
          {busy && <p role="status">Aligning wafer positions…</p>}
        </>
      )}
      {error && (
        <p role="alert" className="sp-warning">
          {error}
        </p>
      )}
      {batch && focus && (
        <>
          <p role="status">
            {batch.source} · {batch.results.length} wafers. A negative change
            means refitting reduced RMS on the same reserved marks.
          </p>
          <div className="sp-stats">
            <Stat
              label="Within limit"
              value={batch.withinLimit + ' / ' + batch.results.length}
            />
            <Stat
              label="Mean RMS change"
              value={nm(batch.meanChange) + ' nm'}
            />
            <Stat
              label="Largest refit RMS"
              value={nm(batch.results[batch.worstWafer - 1].refit.rms) + ' nm'}
              detail={'Wafer ' + batch.worstWafer}
            />
          </div>
          <StudyTable name="Later wafer comparison">
            <table>
              <thead>
                <tr>
                  <th>Wafer</th>
                  <th>Frozen RMS (nm)</th>
                  <th>Refit RMS (nm)</th>
                  <th>Change (nm)</th>
                  <th>Refit P95 (nm)</th>
                  <th>Limit</th>
                </tr>
              </thead>
              <tbody>
                {batch.results.map((r) => (
                  <tr key={r.wafer} data-on={selected === r.wafer}>
                    <td>
                      <button
                        type="button"
                        className="sp-link"
                        aria-label={'Inspect wafer ' + r.wafer}
                        aria-pressed={selected === r.wafer}
                        onClick={() => inspect(r.wafer)}
                      >
                        {r.wafer}
                      </button>
                    </td>
                    <td>{nm(r.transfer.rms)}</td>
                    <td>{nm(r.refit.rms)}</td>
                    <td>{nm(r.change)}</td>
                    <td>{nm(r.refit.p95)}</td>
                    <td>{r.meets ? 'Within' : 'Over'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </StudyTable>
          {profile && <WaferSiteReview profile={profile} />}
          <h4>Wafer {selected} · reserved marks</h4>
          <p>
            {focus.refit.n} scored · {focus.ignored} ignored · mean residual (
            {nm(focus.refit.biasX)}, {nm(focus.refit.biasY)}) nm
          </p>
          <StudyTable name="Later wafer sector errors">
            <table>
              <thead>
                <tr>
                  <th>Sector</th>
                  <th>Marks</th>
                  <th>Frozen RMS (nm)</th>
                  <th>Refit RMS (nm)</th>
                  <th>Peak refit error (nm)</th>
                </tr>
              </thead>
              <tbody>
                {focus.refit.sectors.map((r) => (
                  <tr key={r.sector}>
                    <td>
                      {r.sector * 60 - 180}° to {r.sector * 60 - 120}°
                    </td>
                    <td>{r.n}</td>
                    <td>{nm(focus.transfer.sectors[r.sector].rms)}</td>
                    <td>{nm(r.rms)}</td>
                    <td>{nm(r.peak)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </StudyTable>
          <p className="sp-note">
            The limit is a research setting. Each wafer contributes equally to
            the mean. Reusing a batch to choose another plan makes that
            comparison exploratory. The confirmation export contains
            measurements from the reference and later wafers at all required
            positions.
          </p>
        </>
      )}
    </section>
  )
}
