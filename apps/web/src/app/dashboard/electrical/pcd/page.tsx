'use client'

import { useMemo, useState } from 'react'
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  ReferenceLine,
} from 'recharts'
import { Activity, Loader2, Play, FlaskConical, AlertCircle, AlertTriangle } from 'lucide-react'
import { electricalAPI, getErrorMessage, type PCDResult } from '@/lib/api-client'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { Badge } from '@/components/ui/badge'
import { Label } from '@/components/ui/label'
import { Textarea } from '@/components/ui/textarea'
import { Input } from '@/components/ui/input'

interface ParsedTransient {
  time_s: number[]
  signal: number[]
}

// Parse a pasted "time_seconds, signal" table into two parallel numeric arrays.
// Tolerant of comma OR whitespace separators; skips blank / header / non-numeric
// lines so a pasted CSV with a header row still works.
function parseTransient(text: string): ParsedTransient {
  const time_s: number[] = []
  const signal: number[] = []
  for (const rawLine of text.split('\n')) {
    const line = rawLine.trim()
    if (!line || line.startsWith('#')) continue
    const parts = line.split(/[,\s]+/).filter(Boolean)
    if (parts.length < 2) continue
    const t = Number(parts[0])
    const sig = Number(parts[1])
    if (!Number.isFinite(t) || !Number.isFinite(sig)) continue
    time_s.push(t)
    signal.push(sig)
  }
  return { time_s, signal }
}

// Build a deterministic single-exponential photoconductance decay to use as
// convenient INPUT. NOT a random "result": a clean exp(-t/tau) decay with
// tau = 100 us (so the log-linear fit should recover ~100 us) plus a small
// constant baseline. No Math.random anywhere.
function buildSampleTransient(): string {
  const lines: string[] = []
  const tEnd = 6e-4 // seconds
  const steps = 300
  const tau = 1e-4 // 100 us
  const baseline = 0.001
  for (let i = 0; i <= steps; i++) {
    const t = (tEnd * i) / steps
    const sig = Math.exp(-t / tau) + baseline
    lines.push(`${t.toExponential(6)}, ${sig.toExponential(6)}`)
  }
  return lines.join('\n')
}

export default function PCDPage() {
  const [input, setInput] = useState('')
  const [fitFloor, setFitFloor] = useState('0.05')

  const [result, setResult] = useState<PCDResult | null>(null)
  const [times, setTimes] = useState<number[]>([])
  const [signals, setSignals] = useState<number[]>([])
  const [isPending, setIsPending] = useState(false)
  const [error, setError] = useState<unknown>(null)

  const handleAnalyze = async () => {
    setError(null)
    const parsed = parseTransient(input)
    if (parsed.time_s.length < 5) {
      setError(
        new Error(
          'Need at least 5 valid "time_seconds, signal" data points. Paste a transient or click "Load sample".',
        ),
      )
      return
    }
    const floor = Number(fitFloor)
    const fit_floor_fraction = Number.isFinite(floor) ? floor : undefined
    setIsPending(true)
    try {
      const res = await electricalAPI.analyzePcd({
        time_s: parsed.time_s,
        signal: parsed.signal,
        fit_floor_fraction,
      })
      setResult(res)
      setTimes(parsed.time_s)
      setSignals(parsed.signal)
    } catch (e) {
      setResult(null)
      setError(e)
    } finally {
      setIsPending(false)
    }
  }

  const handleLoadSample = () => {
    setInput(buildSampleTransient())
    setError(null)
  }

  // Pair the parsed transient for the chart. We plot the raw signal vs time,
  // plus a second line of the natural log of the (positive) signal so the
  // single-exponential decay shows up as a straight line.
  const chartData = useMemo(() => {
    return times.map((t, i) => {
      const s = signals[i] ?? 0
      return {
        time: t,
        signal: s,
        logSignal: s > 0 ? Math.log(s) : null,
      }
    })
  }, [times, signals])

  const poorFit = result != null && result.r_squared < 0.95

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex items-center gap-4">
        <div className="w-12 h-12 bg-gradient-to-br from-emerald-500 to-teal-500 rounded-xl flex items-center justify-center">
          <Activity className="w-6 h-6 text-white" />
        </div>
        <div>
          <h1 className="text-3xl font-bold text-gray-900">Photoconductance Decay (PCD)</h1>
          <p className="text-gray-600 mt-1">
            Effective minority-carrier lifetime from a single-exponential (log-linear) fit of the
            decay tail — computed by the analysis backend.
          </p>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Input panel */}
        <Card>
          <CardHeader>
            <CardTitle>Transient Input</CardTitle>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="space-y-2">
              <Label htmlFor="transient">Decay transient (time_seconds, signal per line)</Label>
              <Textarea
                id="transient"
                value={input}
                onChange={(e) => setInput(e.target.value)}
                placeholder={'0.0, 1.001\n2.0e-6, 0.981\n4.0e-6, 0.962\n…'}
                rows={12}
                className="font-mono text-xs"
              />
              <p className="text-xs text-muted-foreground">
                Paste CSV or whitespace-separated values, one point per line. Comma or whitespace
                separators are both accepted; blank and non-numeric lines are ignored. Scientific
                notation (e.g. 2.0e-6) is supported.
              </p>
            </div>

            <div className="space-y-2">
              <Label htmlFor="fit-floor">Fit floor (fraction of peak)</Label>
              <Input
                id="fit-floor"
                type="number"
                step="0.01"
                min="0"
                max="1"
                value={fitFloor}
                onChange={(e) => setFitFloor(e.target.value)}
                className="font-mono"
              />
              <p className="text-xs text-muted-foreground">
                Only points above this fraction of the peak signal are used for the log-linear fit
                (default 0.05). Raising it restricts the fit to the early, cleaner part of the
                decay.
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-3">
              <Button onClick={handleAnalyze} disabled={isPending} className="flex items-center gap-2">
                {isPending ? (
                  <Loader2 className="w-4 h-4 animate-spin" />
                ) : (
                  <Play className="w-4 h-4" />
                )}
                Analyze
              </Button>
              <Button variant="outline" onClick={handleLoadSample} className="flex items-center gap-2">
                <FlaskConical className="w-4 h-4" />
                Load sample
              </Button>
            </div>
            <p className="text-xs text-muted-foreground">
              &ldquo;Load sample&rdquo; fills in a deterministic single-exponential decay (τ = 100 µs
              over 600 µs). This is sample INPUT data only — every result below is computed by the
              backend.
            </p>

            {error != null && (
              <div className="flex items-start gap-2 rounded-lg border border-red-200 bg-red-50 p-3 text-sm text-red-700">
                <AlertCircle className="mt-0.5 h-4 w-4 flex-shrink-0" />
                <span>{getErrorMessage(error)}</span>
              </div>
            )}
          </CardContent>
        </Card>

        {/* Results panel */}
        <Card>
          <CardHeader>
            <CardTitle>Results</CardTitle>
          </CardHeader>
          <CardContent>
            {!result && !isPending && (
              <div className="py-12 text-center text-muted-foreground">
                <Activity className="mx-auto mb-4 h-12 w-12 opacity-20" />
                <p className="text-sm">
                  Paste a decay transient (or load the sample) and click Analyze to see backend
                  results.
                </p>
              </div>
            )}

            {isPending && (
              <div className="py-12 text-center text-muted-foreground">
                <Loader2 className="mx-auto mb-4 h-8 w-8 animate-spin" />
                <p className="text-sm">Fitting decay…</p>
              </div>
            )}

            {result && !isPending && (
              <div className="space-y-5">
                {/* Hero number: effective lifetime */}
                <div className="rounded-lg border bg-emerald-50 p-4">
                  <p className="text-xs font-medium text-emerald-700">Effective lifetime</p>
                  <p className="mt-1 text-4xl font-bold text-emerald-900">
                    {result.effective_lifetime_us.toFixed(1)}{' '}
                    <span className="text-2xl font-semibold">µs</span>
                  </p>
                  <p className="mt-1 text-xs text-emerald-700">
                    τ = {result.effective_lifetime_s.toExponential(3)} s
                  </p>
                </div>

                <div className="grid grid-cols-2 gap-3">
                  <div className="rounded-lg border p-3">
                    <p className="text-xs font-medium text-muted-foreground">Fit quality R²</p>
                    <p className="mt-1 text-lg font-bold">{result.r_squared.toFixed(4)}</p>
                  </div>
                  <div className="rounded-lg border p-3">
                    <p className="text-xs font-medium text-muted-foreground">Decay rate</p>
                    <p className="mt-1 text-lg font-bold">
                      {result.decay_rate_per_s.toExponential(2)} s⁻¹
                    </p>
                  </div>
                </div>

                <p className="text-xs text-muted-foreground">
                  Fit over <span className="font-mono">{result.fit_points}</span> points · peak at{' '}
                  <span className="font-mono">{result.peak_time_s.toExponential(3)} s</span> ·
                  baseline subtracted{' '}
                  <span className="font-mono">{result.baseline_subtracted.toExponential(3)}</span>
                </p>

                {poorFit && (
                  <div className="flex items-start gap-2 rounded-lg border border-amber-200 bg-amber-50 p-3 text-xs text-amber-800">
                    <AlertTriangle className="mt-0.5 h-4 w-4 flex-shrink-0" />
                    <span>
                      R² &lt; 0.95 — a single exponential is a poor fit here. The decay may be
                      multi-exponential or injection-dependent (surface vs. bulk recombination),
                      so treat the effective lifetime as approximate.
                    </span>
                  </div>
                )}

                <div>
                  <p className="mb-2 text-sm font-medium">
                    Decay transient{' '}
                    <Badge variant="outline">{result.fit_points} fit points</Badge>
                  </p>
                  <div className="h-64 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={chartData} margin={{ top: 5, right: 10, bottom: 20, left: 0 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
                        <XAxis
                          dataKey="time"
                          type="number"
                          domain={['dataMin', 'dataMax']}
                          tick={{ fontSize: 11 }}
                          tickFormatter={(v: number) => v.toExponential(1)}
                          label={{ value: 'Time (s)', position: 'insideBottom', offset: -10, fontSize: 11 }}
                        />
                        <YAxis
                          tick={{ fontSize: 11 }}
                          label={{ value: 'Signal', angle: -90, position: 'insideLeft', fontSize: 11 }}
                        />
                        <Tooltip
                          formatter={(value: number, name: string) => [
                            value.toExponential(4),
                            name === 'logSignal' ? 'ln(signal)' : 'Signal',
                          ]}
                          labelFormatter={(label: number) => `${label.toExponential(3)} s`}
                        />
                        <Line
                          type="monotone"
                          dataKey="signal"
                          stroke="#10b981"
                          dot={false}
                          strokeWidth={2}
                          isAnimationActive={false}
                        />
                        <Line
                          type="monotone"
                          dataKey="logSignal"
                          stroke="#6366f1"
                          dot={false}
                          strokeWidth={1}
                          strokeDasharray="4 4"
                          isAnimationActive={false}
                          connectNulls
                        />
                        <ReferenceLine x={result.peak_time_s} stroke="#f97316" strokeDasharray="4 4" />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                  <p className="mt-1 text-xs text-muted-foreground">
                    Solid green: raw signal vs. time. Dashed indigo: ln(signal) — a single
                    exponential decay is a straight line here. Orange marker: peak time.
                  </p>
                </div>
              </div>
            )}
          </CardContent>
        </Card>
      </div>
    </div>
  )
}
