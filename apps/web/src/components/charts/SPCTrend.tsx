'use client'

import React, { useEffect, useState } from 'react'
import {
  CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from 'recharts'

type Read<T> = (signal: AbortSignal) => Promise<T>

/** Pass a memoized read. Requests never overlap and old responses cannot replace a new selection. */
export function useSPCRead<T>(read: Read<T> | null, revision: number, pollMs = 0) {
  const [result, setResult] = useState<{
    read: Read<T>
    revision: number
    value?: T
    error?: string
  }>()
  useEffect(() => {
    if (!read) return
    const controller = new AbortController()
    const { signal } = controller
    let timer: ReturnType<typeof setTimeout> | undefined

    const load = async () => {
      try {
        const value = await read(signal)
        if (!signal.aborted) setResult({ read, revision, value })
      } catch (error) {
        if (!signal.aborted) setResult({
          read, revision, error: error instanceof Error ? error.message : 'SPC data unavailable.',
        })
      } finally {
        if (pollMs && !signal.aborted) timer = setTimeout(load, pollMs)
      }
    }
    void load()
    return () => {
      controller.abort()
      clearTimeout(timer)
    }
  }, [read, revision, pollMs])

  const current = result?.read === read && result?.revision === revision ? result : undefined
  return { value: current?.value, loading: !!read && !current, error: current?.error }
}

export function formatSPC(value?: number | null, digits = 3) {
  if (value == null || !Number.isFinite(value)) return '—'
  if (value !== 0 && (Math.abs(value) < 10 ** -digits || Math.abs(value) >= 1e6)) {
    return value.toExponential(digits)
  }
  return value.toLocaleString(undefined, { maximumFractionDigits: digits })
}

export function SPCPager({ label, page, onPage, hasNext, disabled = false }: {
  label: string
  page: number
  onPage: (page: number) => void
  hasNext: boolean
  disabled?: boolean
}) {
  if (!page && !hasNext) return null
  const style = 'rounded-md border border-gray-300 px-3 py-1.5 hover:bg-gray-50 disabled:opacity-40'
  return (
    <nav aria-label={label + ' pages'} className="flex flex-wrap items-center justify-between gap-2 py-2 text-sm text-gray-700">
      <button type="button" className={style} disabled={disabled || !page}
        aria-label={'Previous ' + label} onClick={() => onPage(page - 1)}>Previous</button>
      <span>Page {page + 1}</span>
      <button type="button" className={style} disabled={disabled || !hasNext}
        aria-label={'Next ' + label} onClick={() => onPage(page + 1)}>Next</button>
    </nav>
  )
}

export interface SPCMeasurement {
  id: string
  value: number
  ts: string
  flagged: boolean
  rules?: string[] | null
  group?: string | null
}

interface TrendProps {
  points: SPCMeasurement[]
  parameter: string
  ucl: number | null
  lcl: number | null
  usl: number | null
  lsl: number | null
  target?: number | null
  center?: number | null
}

export function SPCTrend({ points, parameter, ucl, lcl, usl, lsl, target, center }: TrendProps) {
  if (!points.length) return <p className="py-10 text-center text-gray-500">No measurements in this range.</p>
  // Both APIs paginate from the newest measurement. Plot each page in time order.
  const data = [...points].reverse().map((point, i) => ({
    ...point, index: i + 1, flaggedValue: point.flagged ? point.value : null,
  }))
  const guides: [string, number | null | undefined, string, string?][] = [
    ['UCL', ucl, '#b91c1c'], ['LCL', lcl, '#b91c1c'],
    ['USL', usl, '#b45309', '6 4'], ['LSL', lsl, '#b45309', '6 4'],
    ['Target', target, '#047857'], ['Center', center, '#047857'],
  ]
  return (
    <div className="min-w-0 space-y-3">
      <div className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-gray-600">
        {guides.map(([name, value, color]) => value != null && (
          <span key={name} style={{ color }}>{name} {formatSPC(value, 5)}</span>
        ))}
        <span className="text-red-700">Red markers indicate recorded violations</span>
      </div>
      <div className="h-72 min-w-0 w-full">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={data} margin={{ top: 16, right: 46, left: 6, bottom: 6 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
            <XAxis dataKey="index" minTickGap={16} tick={{ fontSize: 11 }} />
            <YAxis domain={['auto', 'auto']} tick={{ fontSize: 11 }} width={65}
              tickFormatter={(value: number) => formatSPC(value, 4)} />
            <Tooltip content={({ active, payload }) => {
              if (!active || !payload?.length) return null
              const p = payload[0].payload as SPCMeasurement
              return (
                <div className="max-w-60 rounded-lg border bg-white p-3 text-sm shadow-lg">
                  <p className="font-semibold">{parameter} {formatSPC(p.value, 6)}</p>
                  <p className="text-xs text-gray-500">{new Date(p.ts).toLocaleString()}</p>
                  {p.group && <p>Subgroup {p.group}</p>}
                  {p.flagged && <p className="text-red-700">{p.rules?.join(', ') || 'Flagged'}</p>}
                </div>
              )
            }} />
            {guides.map(([name, value, color, dash]) => value != null && (
              <ReferenceLine key={name} ifOverflow="extendDomain" y={value} stroke={color}
                strokeDasharray={dash} label={{ value: name, position: 'right', fill: color, fontSize: 11 }} />
            ))}
            <Line type="linear" name={parameter} dataKey="value" stroke="#2563eb"
              strokeWidth={2} dot={{ r: 2.5, fill: '#2563eb' }} isAnimationActive={false} />
            <Line dataKey="flaggedValue" stroke="none" dot={{ r: 4, fill: '#b91c1c' }}
              activeDot={false} isAnimationActive={false} />
          </LineChart>
        </ResponsiveContainer>
      </div>
      <p className="text-xs text-gray-500">
        {data.length} {data.length === 1 ? 'measurement' : 'measurements'} in sample order from {new Date(data[0].ts).toLocaleString()}
        {' to '}{new Date(data[data.length - 1].ts).toLocaleString()}
      </p>
      <details>
        <summary className="cursor-pointer text-sm font-medium text-blue-700">Measurement table</summary>
        <div className="mt-2 max-h-64 overflow-auto">
          <table className="w-full text-left text-sm">
            <caption className="sr-only">{parameter} measurements in chronological order</caption>
            <thead className="sticky top-0 bg-gray-50">
              <tr><th scope="col">Local time</th><th scope="col">Value</th><th scope="col">Flags</th></tr>
            </thead>
            <tbody>
              {data.map(p => (
                <tr key={p.id} className="border-t">
                  <td className="py-1 pr-3">{new Date(p.ts).toLocaleString()}</td>
                  <td className="pr-3 font-mono">{p.value}</td>
                  <td className={p.flagged ? 'text-red-700' : 'text-gray-500'}>
                    {p.flagged ? p.rules?.join(', ') || 'Flagged' : '—'}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </div>
  )
}
