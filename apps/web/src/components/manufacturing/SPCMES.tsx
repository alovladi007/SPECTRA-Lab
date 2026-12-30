'use client'

import React, { useCallback, useState } from 'react'
import { Activity, AlertTriangle, RefreshCw } from 'lucide-react'
import { useAuth } from '@/stores'
import {
  spcApi, type ControlStatus, type SPCDashboardResponse,
  type SPCViolationSummary, type UnifiedSPCSeries,
} from '@/lib/api/spc'
import { formatSPC, SPCPager, SPCTrend, useSPCRead } from '@/components/charts/SPCTrend'

const SERIES_PAGE = 40
const POINT_PAGE = 200
const VIOLATION_PAGE = 12
const panel = 'min-w-0 rounded-lg border border-gray-200 bg-white p-4 shadow-sm sm:p-5'
const action = 'rounded-md border border-gray-300 px-3 py-2 text-sm font-medium hover:bg-gray-50'

const statusView: Record<ControlStatus, [string, string]> = {
  NO_DATA: ['No samples', 'bg-gray-100 text-gray-700'],
  IN_CONTROL: ['No flags', 'bg-green-100 text-green-800'],
  WARNING: ['Warning', 'bg-amber-100 text-amber-800'],
  OUT_OF_CONTROL: ['Out of control', 'bg-red-100 text-red-800'],
}

function Status({ series }: { series: UnifiedSPCSeries }) {
  const [label, style] = statusView[series.sample_count ? series.control_status : 'NO_DATA']
  return <span className={'whitespace-nowrap rounded-full px-2 py-1 text-xs font-medium ' + style}>{label}</span>
}

function Totals({ data }: { data: SPCDashboardResponse }) {
  const summary = data.capability_summary
  const counts = [
    ['Series', data.total_series, 'text-gray-900'],
    ['No samples', data.no_data_count, 'text-gray-600'],
    ['No flags', data.in_control_count, 'text-green-800'],
    ['Warning', data.warning_count, 'text-amber-800'],
    ['Out of control', data.out_of_control_count, 'text-red-800'],
    ['Flagged points', data.total_violations, 'text-red-800'],
  ] as const
  return (
    <section aria-label="Organization totals" className="space-y-3">
      <dl className="grid grid-cols-2 gap-2 sm:grid-cols-3 xl:grid-cols-6">
        {counts.map(([label, count, style]) => (
          <div key={label} className="rounded-lg border border-gray-200 bg-white p-3">
            <dt className="text-xs text-gray-600">{label}</dt>
            <dd className={'mt-1 text-xl font-semibold tabular-nums ' + style}>{count.toLocaleString()}</dd>
          </div>
        ))}
      </dl>
      <p className="text-xs leading-relaxed text-gray-600">
        Totals cover all series and their recorded history. One or two flagged points indicate a warning.
        Three or more indicate out of control. An absence of flags alone does not establish process stability.
      </p>
      {data.total_series > 0 && (
        <div className="flex flex-wrap gap-x-6 gap-y-1 rounded-lg bg-blue-50 px-4 py-3 text-sm text-blue-950">
          <span>Diffusion <strong>{data.by_process.diffusion}</strong></span>
          <span>CVD <strong>{data.by_process.cvd}</strong></span>
          <span>Oxidation <strong>{data.by_process.oxidation}</strong></span>
          <span>Mean Cpk <strong>{formatSPC(summary.average_cpk)}</strong> across {summary.series_count} reporting series</span>
        </div>
      )}
    </section>
  )
}

function SeriesView({ series, revision }: { series: UnifiedSPCSeries; revision: number }) {
  const [page, setPage] = useState(0)
  const read = useCallback((signal: AbortSignal) => spcApi.getSeriesPoints(
    series.id, { skip: page * POINT_PAGE, limit: POINT_PAGE }, signal,
  ), [series.id, page])
  const history = useSPCRead(read, revision)
  const measures = [
    ['Mean', series.mean], ['Standard deviation', series.std_dev],
    ['Cp', series.cp], ['Cpk', series.cpk],
  ] as const
  return (
    <section className={panel + ' space-y-4'} aria-label="Series details">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="min-w-0 break-words">
          <h2 className="text-lg font-semibold">{series.name}</h2>
          <p className="text-sm text-gray-600">
            {series.parameter} · {series.process_type}
            {series.chart_type && ' · ' + series.chart_type}
          </p>
        </div>
        <Status series={series} />
      </div>
      {history.loading ? (
        <p className="py-10 text-center text-gray-500" role="status">Loading measurements…</p>
      ) : history.error ? (
        <p className="text-sm text-red-700" role="alert">{history.error}</p>
      ) : (
        <SPCTrend
          points={(history.value || []).map(p => ({
            ...p, flagged: !!p.violates_rule, rules: p.rule_violations,
          }))}
          parameter={series.parameter}
          ucl={series.ucl} lcl={series.lcl} target={series.target} usl={series.usl} lsl={series.lsl}
        />
      )}
      <SPCPager label="measurements" page={page} onPage={setPage}
        disabled={history.loading} hasNext={(page + 1) * POINT_PAGE < series.sample_count} />
      <div className="space-y-3 border-t pt-4">
        <h3 className="text-sm font-semibold">Series capability</h3>
        <dl className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          {measures.map(([name, value]) => (
            <div key={name}>
              <dt className="text-xs text-gray-600">{name}</dt>
              <dd className="font-semibold tabular-nums">{series.sample_count ? formatSPC(value, 4) : '—'}</dd>
            </div>
          ))}
        </dl>
        <p className="text-xs leading-relaxed text-gray-600">
          The service reports these metrics for the series. A dash indicates an unavailable value.
          The chart shows up to {POINT_PAGE} points per page, starting with the newest page.
        </p>
      </div>
    </section>
  )
}

function Violations({ recent, revision, loading }: {
  recent?: SPCViolationSummary[]
  revision: number
  loading: boolean
}) {
  const [range, setRange] = useState<{ start: string; end: string } | null>(null)
  const [page, setPage] = useState(0)
  const [validation, setValidation] = useState('')
  const read = useCallback((signal: AbortSignal) => spcApi.getViolations({
    start_date: range?.start ? range.start + 'T00:00:00Z' : undefined,
    end_date: range?.end ? range.end + 'T23:59:59.999999Z' : undefined,
    skip: page * VIOLATION_PAGE,
    limit: VIOLATION_PAGE + 1,
  }, signal), [range, page])
  const filtered = useSPCRead(range ? read : null, revision)
  const rows = range ? filtered.value?.slice(0, VIOLATION_PAGE) : recent

  function apply(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const fields = new FormData(event.currentTarget)
    const start = String(fields.get('start') || '')
    const end = String(fields.get('end') || '')
    if (start && end && start > end) {
      setValidation('The start date must precede or match the end date.')
      return
    }
    setValidation('')
    setPage(0)
    setRange({ start, end })
  }

  return (
    <section className={panel + ' space-y-4'} aria-label="Violation history">
      <div>
        <h2 className="font-semibold">Violations</h2>
        <p className="text-xs text-gray-600">
          {range
            ? 'Counts from ' + (range.start || 'the beginning') + ' through ' + (range.end || 'the latest record') + ' in UTC, ranked by flagged points.'
            : 'Up to ten series with the latest violations. Counts cover each series’ recorded history.'}
        </p>
      </div>
      <form className="flex flex-wrap items-end gap-3" onSubmit={apply} onReset={() => {
        setRange(null)
        setPage(0)
        setValidation('')
      }}>
        <label className="grid gap-1 text-xs">From (UTC)
          <input type="date" name="start" className="rounded-md border border-gray-300 px-2 py-2 text-sm" />
        </label>
        <label className="grid gap-1 text-xs">Through (UTC)
          <input type="date" name="end" className="rounded-md border border-gray-300 px-2 py-2 text-sm" />
        </label>
        <button className={action} type="submit">Apply dates</button>
        <button className={action} type="reset">Recent</button>
      </form>
      {validation && <p role="alert" className="text-sm text-red-700">{validation}</p>}
      {filtered.loading || (!range && loading) ? (
        <p role="status" className="text-sm text-gray-500">Loading violations…</p>
      ) : filtered.error || !rows ? (
        <p role="alert" className="text-sm text-red-700">{filtered.error || 'Violation history unavailable.'}</p>
      ) : rows.length ? (
        <div className="overflow-auto">
          <table className="w-full text-left text-sm">
            <caption className="sr-only">Recorded violations by series</caption>
            <thead className="text-xs text-gray-600">
              <tr>
                <th className="py-2 pr-4" scope="col">Series</th>
                <th className="pr-4" scope="col">Flagged points</th>
                <th scope="col">Latest flag (UTC)</th>
              </tr>
            </thead>
            <tbody>
              {rows.map(row => (
                <tr key={row.series_id} className="border-t">
                  <td className="py-2 pr-4">
                    <span className="font-medium">{row.series_name}</span>
                    <p className="text-xs text-gray-500">{row.parameter} · {row.process_type}</p>
                  </td>
                  <td className="font-semibold text-red-700">{row.violation_count}</td>
                  <td>{row.latest_violation_time ? new Date(row.latest_violation_time).toLocaleString(undefined, { timeZone: 'UTC' }) : '—'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <p className="text-sm text-gray-600">No flagged measurements in this range.</p>
      )}
      <SPCPager label="violations" page={page} onPage={setPage}
        disabled={filtered.loading} hasNext={(filtered.value?.length ?? 0) > VIOLATION_PAGE} />
    </section>
  )
}

function Monitoring() {
  const [revision, setRevision] = useState(0)
  const [page, setPage] = useState(0)
  const [choice, setChoice] = useState<string | null>(null)
  const read = useCallback((signal: AbortSignal) => spcApi.getSeries({
    skip: page * SERIES_PAGE, limit: SERIES_PAGE + 1,
  }, signal), [page])
  const summary = useSPCRead(spcApi.getDashboard, revision)
  const series = useSPCRead(read, revision)
  const items = series.value?.slice(0, SERIES_PAGE) ?? []
  const selected = items.find(s => s.id === choice) ?? items[0]

  return (
    <div className="min-h-screen bg-gray-50 p-3 text-gray-900 sm:p-6">
      <div className="mx-auto max-w-7xl space-y-5">
        <header className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h1 className="text-2xl font-bold">Statistical Process Control</h1>
            <p className="text-sm text-gray-600">Diffusion, CVD and oxidation measurements</p>
          </div>
          <button type="button" onClick={() => setRevision(v => v + 1)}
            className="inline-flex items-center gap-2 rounded-md bg-blue-700 px-4 py-2 text-sm text-white hover:bg-blue-800">
            <RefreshCw className="h-4 w-4" aria-hidden="true" />Refresh
          </button>
        </header>
        {summary.loading ? (
          <p role="status" className="text-sm text-gray-500">Loading organization totals…</p>
        ) : summary.error ? (
          <p role="alert" className="rounded-md bg-red-50 p-3 text-sm text-red-700">Organization totals unavailable. {summary.error}</p>
        ) : summary.value && <Totals data={summary.value} />}

        {series.loading ? (
          <div role="status" className={panel + ' flex items-center gap-2'}>
            <Activity className="h-5 w-5 animate-pulse" aria-hidden="true" />Loading SPC series…
          </div>
        ) : series.error ? (
          <div role="alert" className={panel + ' space-y-2'}>
            <h2 className="flex items-center gap-2 font-semibold">
              <AlertTriangle className="h-5 w-5 text-red-700" aria-hidden="true" />Could not load SPC data
            </h2>
            <p className="text-sm text-red-700">{series.error}</p>
            <button type="button" className={action} onClick={() => setRevision(v => v + 1)}>Retry</button>
          </div>
        ) : (
          <div className="grid min-w-0 gap-4 lg:grid-cols-3">
            <section className={panel + ' space-y-3'} aria-label="Series selection">
              <h2 className="font-semibold">SPC series</h2>
              {items.length === 0 && (
                <p className="text-sm text-gray-600">{page ? 'No series on this page.' : 'No SPC series yet.'}</p>
              )}
              <div className="max-h-72 divide-y overflow-y-auto lg:max-h-[600px]">
                {items.map(s => (
                  <button type="button" key={s.id} aria-pressed={s.id === selected?.id}
                    className={'w-full rounded-md p-3 text-left hover:bg-blue-50 focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-blue-600 ' +
                      (s.id === selected?.id ? 'bg-blue-50' : '')}
                    onClick={() => setChoice(s.id)}>
                    <span className="flex flex-wrap items-center justify-between gap-1">
                      <span className="min-w-0 break-words text-sm font-semibold">{s.name}</span>
                      <Status series={s} />
                    </span>
                    <span className="block break-words text-xs text-gray-500">{s.parameter} · {s.process_type}</span>
                    <span className="mt-2 block text-xs text-gray-600">
                      {s.sample_count} measurements · {s.violation_count} flagged · Cpk {s.sample_count ? formatSPC(s.cpk) : '—'}
                    </span>
                  </button>
                ))}
              </div>
              <SPCPager label="series" page={page} hasNext={(series.value?.length ?? 0) > SERIES_PAGE}
                onPage={v => { setPage(v); setChoice(null) }} />
            </section>
            <div className="min-w-0 lg:col-span-2">
              {selected ? (
                <SeriesView series={selected} key={selected.id} revision={revision} />
              ) : (
                <p className={panel + ' text-sm text-gray-600'}>A chart will appear when measurements are available.</p>
              )}
            </div>
          </div>
        )}
        <Violations recent={summary.value?.recent_violations} revision={revision} loading={summary.loading} />
      </div>
    </div>
  )
}

export function SPCMES() {
  const { user } = useAuth()
  return <Monitoring key={user?.organization_id + '/' + user?.id} />
}

export default SPCMES
