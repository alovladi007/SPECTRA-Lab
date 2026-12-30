'use client'

import React, { useCallback, useEffect, useState } from 'react'
import { AlertTriangle, RefreshCw } from 'lucide-react'
import { useAuth, useAuthStore } from '@/stores'
import {
  processSpcApi, type ProcessSPCSeries, type ProcessSPCPoint,
} from '@/lib/api/spc'
import { formatSPC, SPCPager, SPCTrend, useSPCRead } from '@/components/charts/SPCTrend'

const SERIES_PAGE = 40
const HISTORY_PAGE = 100
const ALERT_PAGE = 25
const panel = 'min-w-0 rounded-lg border border-gray-200 bg-white p-4 shadow-sm sm:p-5'

type ValidPoint = ProcessSPCPoint & { value: number }

function WindowStats({ points, series }: { points: ValidPoint[]; series: ProcessSPCSeries }) {
  if (!points.length) return null

  const count = points.length
  const mean = points.reduce((sum, p) => sum + p.value, 0) / count
  const deviation = count > 1
    ? Math.sqrt(points.reduce((sum, p) => sum + (p.value - mean) ** 2, 0) / (count - 1))
    : null
  const low = series.spec_lcl
  const high = series.spec_ucl
  const evaluated = points.filter(p => Array.isArray(p.violations?.rules))
  const flagged = evaluated.filter(p => p.violations.rules?.length).length
  const validSpecs = low != null && high != null && high > low
  const cp = validSpecs && deviation && deviation > 0 ? (high - low) / (6 * deviation) : null
  const cpk = validSpecs && deviation && deviation > 0
    ? Math.min(high - mean, mean - low) / (3 * deviation)
    : null
  const values = [
    ['Mean', formatSPC(mean, 5)],
    ['Sample deviation', formatSPC(deviation, 5)],
    ['Pp estimate', formatSPC(cp)],
    ['Ppk estimate', formatSPC(cpk)],
    ['Flagged / evaluated', evaluated.length ? flagged + ' / ' + evaluated.length : '—'],
  ]
  return (
    <section className="space-y-3 border-t pt-4" aria-label="Displayed measurement statistics">
      <h3 className="font-semibold">Statistics for the displayed measurements</h3>
      <dl className="grid grid-cols-2 gap-3 md:grid-cols-5">
        {values.map(([name, value]) => (
          <div key={name}>
            <dt className="text-xs text-gray-600">{name}</dt>
            <dd className="font-semibold tabular-nums">{value}</dd>
          </div>
        ))}
      </dl>
      <p className="text-xs leading-relaxed text-gray-600">
        Pp and Ppk use the overall sample deviation on this page. They require two ordered specification
        limits and nonzero spread. Only measurements with a recorded rule check count as evaluated.
      </p>
    </section>
  )
}

function History({ series, revision }: { series: ProcessSPCSeries; revision: number }) {
  const [page, setPage] = useState(0)
  const read = useCallback((signal: AbortSignal) => processSpcApi.getPoints(
    series.id, { skip: page * HISTORY_PAGE, limit: HISTORY_PAGE + 1 }, signal,
  ), [series.id, page])
  const history = useSPCRead(read, revision, page ? 0 : 5000)
  const rows = history.value?.slice(0, HISTORY_PAGE) ?? []
  const points = rows.filter((row): row is ValidPoint => Number.isFinite(row.value))
  const excluded = rows.length - points.length
  // The rule engine uses the midpoint of the two configured control limits.
  const individual = series.chart_type === 'I-MR' && series.subgroup_size === 1
  const center = individual && series.ctrl_lcl != null && series.ctrl_ucl != null && series.ctrl_ucl > series.ctrl_lcl
    ? series.ctrl_lcl / 2 + series.ctrl_ucl / 2
    : null
  return (
    <section className={panel + ' space-y-4'} aria-label="Measurement history">
      <div>
        <h2 className="break-words text-lg font-semibold">{series.name}</h2>
        <p className="break-words text-sm text-gray-600">
          {[series.path, series.metric, series.chart_type].filter(Boolean).join(' · ')}
        </p>
        <p className="mt-1 text-xs text-gray-500">
          {page ? 'Historical page. Return to the first page for automatic updates.' :
            'Latest measurements refresh every five seconds.'}
          {center != null && ' Center is the midpoint of the control limits.'}
        </p>
      </div>
      {!individual && (
        <p role="status" className="rounded-md bg-amber-50 p-3 text-sm text-amber-900">
          Showing individual readings. Automatic control limits and rule checks require
          an I-MR series with subgroup size one. Review any historical flags separately.
        </p>
      )}
      {history.loading ? (
        <p role="status" className="text-sm text-gray-500">Loading measurements…</p>
      ) : history.error ? (
        <p role="alert" className="text-sm text-red-700">Measurement history unavailable. {history.error}</p>
      ) : (
        <>
          {excluded > 0 && (
            <p role="status" className="rounded-md bg-amber-50 p-3 text-sm text-amber-900">
              {excluded} of {rows.length} readings on this page have missing or invalid values.
              The chart and statistics exclude those readings.
            </p>
          )}
          {(!rows.length || points.length > 0) && (
            <SPCTrend
              points={points.map(p => ({
                ...p, flagged: !!p.violations?.rules?.length, rules: p.violations?.rules, group: p.subgroup,
              }))}
              parameter={series.metric}
              ucl={center == null ? null : series.ctrl_ucl} lcl={center == null ? null : series.ctrl_lcl} center={center}
              usl={series.spec_ucl} lsl={series.spec_lcl}
            />
          )}
          <WindowStats points={points} series={series} />
        </>
      )}
      <SPCPager label="measurements" page={page} onPage={setPage}
        disabled={history.loading} hasNext={(history.value?.length ?? 0) > HISTORY_PAGE} />
    </section>
  )
}

function AlertList({ series, revision, canAcknowledge }: {
  series: ProcessSPCSeries[]
  revision: number
  canAcknowledge: boolean
}) {
  const [page, setPage] = useState(0)
  const [pending, setPending] = useState<string | null>(null)
  const [message, setMessage] = useState('')
  const [failure, setFailure] = useState('')
  const [updates, setUpdates] = useState(0)
  const read = useCallback((signal: AbortSignal) => processSpcApi.getAlerts(
    { skip: page * ALERT_PAGE, limit: ALERT_PAGE + 1 }, signal,
  ), [page])
  const alerts = useSPCRead(read, revision + updates, 10000)

  async function acknowledge(id: string) {
    if (!canAcknowledge || pending) return
    setPending(id)
    setFailure('')
    setMessage('')
    try {
      const response = await processSpcApi.acknowledge(id)
      if (!response.acknowledged || response.id !== id) throw new Error('Acknowledgment was not confirmed.')
      setMessage('Alert acknowledged.')
      setUpdates(value => value + 1)
    } catch (error) {
      setFailure(error instanceof Error ? error.message : 'Could not acknowledge the alert.')
    } finally {
      setPending(null)
    }
  }

  return (
    <section className={panel + ' space-y-3'} aria-label="Unacknowledged alerts">
      <div>
        <h2 className="text-lg font-semibold">Unacknowledged alerts</h2>
        <p className="text-xs text-gray-500">All series in your organization. Refreshes every ten seconds.</p>
      </div>
      {message && <p role="status" className="text-sm text-green-800">{message}</p>}
      {failure && <p role="alert" className="text-sm text-red-700">{failure}</p>}
      {alerts.loading ? (
        <p role="status" className="text-sm text-gray-500">Loading alerts…</p>
      ) : alerts.error ? (
        <p role="alert" className="text-sm text-red-700">Alert feed unavailable. {alerts.error}</p>
      ) : !alerts.value?.length ? (
        <p className="text-sm text-gray-600">{page ? 'No more alerts on this page.' : 'No unacknowledged alerts.'}</p>
      ) : (
        <ul className="divide-y">
          {alerts.value.slice(0, ALERT_PAGE).map(alert => (
            <li key={alert.id} className="flex flex-wrap items-center justify-between gap-3 py-3">
              <div className="min-w-0 flex-1 basis-60 break-words">
                <p className="flex items-center gap-2 text-sm font-semibold">
                  <AlertTriangle aria-hidden="true" className={'h-4 w-4 ' +
                    (alert.severity === 'critical' ? 'text-red-700' : 'text-amber-700')} />
                  {alert.severity} · {alert.rule}
                </p>
                <p className="py-1 text-sm">{alert.summary}</p>
                <p className="text-xs text-gray-600">
                  {series.find(s => s.id === alert.series_id)?.name ?? alert.series_id}
                  {' · '}{new Date(alert.opened_at).toLocaleString()}
                </p>
              </div>
              {canAcknowledge && (
                <button type="button" className="rounded-md border px-3 py-2 text-sm font-medium hover:bg-gray-50 disabled:opacity-50"
                  disabled={pending != null} onClick={() => acknowledge(alert.id)}>
                  {pending === alert.id ? 'Acknowledging…' : 'Acknowledge'}
                </button>
              )}
            </li>
          ))}
        </ul>
      )}
      <SPCPager label="alerts" page={page} onPage={setPage}
        disabled={alerts.loading} hasNext={(alerts.value?.length ?? 0) > ALERT_PAGE} />
    </section>
  )
}

function Monitor({ canAcknowledge }: { canAcknowledge: boolean }) {
  const [revision, setRevision] = useState(0)
  const [page, setPage] = useState(0)
  const [choice, setChoice] = useState('')
  const read = useCallback((signal: AbortSignal) => processSpcApi.getSeries(
    { skip: page * SERIES_PAGE, limit: SERIES_PAGE + 1 }, signal,
  ), [page])
  const series = useSPCRead(read, revision)
  const rows = series.value?.slice(0, SERIES_PAGE) ?? []
  const selected = rows.find(row => row.id === choice) ?? rows[0]

  return (
    <main className="min-h-screen bg-gray-50 p-3 text-gray-900 sm:p-6">
      <div className="mx-auto max-w-6xl space-y-5">
        <header className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h1 className="text-2xl font-bold">SPC Monitoring</h1>
            <p className="text-sm text-gray-600">Process-control measurements and alerts</p>
          </div>
          <button type="button" onClick={() => setRevision(value => value + 1)}
            className="flex items-center gap-2 rounded-md bg-blue-700 px-4 py-2 text-sm text-white hover:bg-blue-800">
            <RefreshCw className="h-4 w-4" aria-hidden="true" />Refresh
          </button>
        </header>
        <section className={panel + ' space-y-2'} aria-label="Series selection">
          {series.loading ? (
            <p role="status" className="text-sm text-gray-500">Loading series…</p>
          ) : series.error ? (
            <p role="alert" className="text-sm text-red-700">Series unavailable. {series.error}</p>
          ) : selected ? (
            <label className="grid gap-2 text-sm font-medium">Control series
              <select className="min-w-0 max-w-full rounded-md border border-gray-300 bg-white p-2"
                value={selected.id} onChange={event => setChoice(event.target.value)}>
                {rows.map(row => <option key={row.id} value={row.id}>{row.name} · {row.metric}</option>)}
              </select>
            </label>
          ) : (
            <p className="text-sm text-gray-600">{page ? 'No series on this page.' : 'No process-control series yet.'}</p>
          )}
          <SPCPager label="series" page={page} onPage={n => { setPage(n); setChoice('') }}
            disabled={series.loading} hasNext={(series.value?.length ?? 0) > SERIES_PAGE} />
        </section>
        {selected && <History key={selected.id} series={selected} revision={revision} />}
        <AlertList series={rows} revision={revision} canAcknowledge={canAcknowledge} />
      </div>
    </main>
  )
}

export function SPCMonitoring() {
  const { user } = useAuth()
  useEffect(() => {
    // Re-key the entire monitor when a different tab switches accounts.
    // Unmounting the old view cancels its poll timers and pending reads.
    const sync = () => useAuthStore.getState()._hydrate()
    const onStorage = (event: StorageEvent) => {
      if (event.key === null || event.key === 'auth_tokens' || event.key === 'auth_user') sync()
    }
    window.addEventListener('storage', onStorage)
    window.addEventListener('pageshow', sync)
    return () => {
      window.removeEventListener('storage', onStorage)
      window.removeEventListener('pageshow', sync)
    }
  }, [])
  if (!user) return null
  const canAcknowledge = ['admin', 'pi', 'engineer'].includes(user.role)
  return <Monitor key={[user.organization_id, user.id, user.role].join('/')} canAcknowledge={canAcknowledge} />
}

export default SPCMonitoring
