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
import { Zap, Loader2, Play, FlaskConical, AlertCircle } from 'lucide-react'
import { electricalAPI, getErrorMessage, type EBICResult } from '@/lib/api-client'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { Badge } from '@/components/ui/badge'
import { Label } from '@/components/ui/label'
import { Textarea } from '@/components/ui/textarea'
import { Input } from '@/components/ui/input'

interface ParsedScan {
  distance_um: number[]
  current: number[]
}

// Parse a pasted "distance_um, current" table into two parallel numeric arrays.
// Tolerant of comma OR whitespace separators; skips blank / header / non-numeric
// lines so a pasted CSV with a header row still works.
function parseScan(text: string): ParsedScan {
  const distance_um: number[] = []
  const current: number[] = []
  for (const rawLine of text.split('\n')) {
    const line = rawLine.trim()
    if (!line || line.startsWith('#')) continue
    const parts = line.split(/[,\s]+/).filter(Boolean)
    if (parts.length < 2) continue
    const x = Number(parts[0])
    const i = Number(parts[1])
    if (!Number.isFinite(x) || !Number.isFinite(i)) continue
    distance_um.push(x)
    current.push(i)
  }
  return { distance_um, current }
}

// Build a deterministic EBIC line scan to use as convenient INPUT. The current
// peaks at the junction (x = 0) and decays into the bulk as I(x) = exp(-x/L)
// with a diffusion length L = 2 µm (plus a tiny baseline). No Math.random.
// This is sample INPUT data only — the diffusion length is recovered by the
// backend fit.
function buildSampleScan(): string {
  const lines: string[] = []
  const L = 2.0 // diffusion length (µm) the backend fit should recover
  for (let k = 0; k <= 240; k++) {
    const x = (k / 240) * 12 // 0 .. 12 µm over 240 steps
    const i = Math.exp(-x / L) + 0.001
    lines.push(`${x.toFixed(4)}, ${i.toFixed(6)}`)
  }
  return lines.join('\n')
}

export default function EBICPage() {
  const [input, setInput] = useState('')
  const [fitFloor, setFitFloor] = useState('0.05')

  const [result, setResult] = useState<EBICResult | null>(null)
  const [distances, setDistances] = useState<number[]>([])
  const [currents, setCurrents] = useState<number[]>([])
  const [isPending, setIsPending] = useState(false)
  const [error, setError] = useState<unknown>(null)

  const handleAnalyze = async () => {
    setError(null)
    const parsed = parseScan(input)
    if (parsed.distance_um.length < 5) {
      setError(
        new Error(
          'Need at least 5 valid "distance_um, current" data points. Paste a line scan or click "Load sample".',
        ),
      )
      return
    }
    const floor = Number(fitFloor)
    setIsPending(true)
    try {
      const res = await electricalAPI.analyzeEbic({
        distance_um: parsed.distance_um,
        current: parsed.current,
        fit_floor_fraction: Number.isFinite(floor) ? floor : undefined,
      })
      setResult(res)
      setDistances(parsed.distance_um)
      setCurrents(parsed.current)
    } catch (e) {
      setResult(null)
      setError(e)
    } finally {
      setIsPending(false)
    }
  }

  const handleLoadSample = () => {
    setInput(buildSampleScan())
    setError(null)
  }

  // Pair the pasted current with the pasted distances for the chart.
  const chartData = useMemo(() => {
    return distances.map((d, i) => ({
      distance: d,
      current: currents[i] ?? 0,
    }))
  }, [distances, currents])

  const lowFit = result != null && result.r_squared < 0.95

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex items-center gap-4">
        <div className="w-12 h-12 bg-gradient-to-br from-amber-500 to-orange-500 rounded-xl flex items-center justify-center">
          <Zap className="w-6 h-6 text-white" />
        </div>
        <div>
          <h1 className="text-3xl font-bold text-gray-900">EBIC Line Scan</h1>
          <p className="text-gray-600 mt-1">
            Electron-beam-induced-current decay fit for the minority-carrier diffusion length —
            computed by the analysis backend.
          </p>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Input panel */}
        <Card>
          <CardHeader>
            <CardTitle>Line Scan Input</CardTitle>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="space-y-2">
              <Label htmlFor="scan">Line scan data (distance_um, current per line)</Label>
              <Textarea
                id="scan"
                value={input}
                onChange={(e) => setInput(e.target.value)}
                placeholder={'0.0, 1.001\n0.05, 0.976\n0.10, 0.952\n…'}
                rows={12}
                className="font-mono text-xs"
              />
              <p className="text-xs text-muted-foreground">
                Paste CSV or whitespace-separated values, one point per line. Current should peak at
                the junction and decay into the bulk. Comma or whitespace separators are both
                accepted; blank and non-numeric lines are ignored.
              </p>
            </div>

            <div className="space-y-2">
              <Label htmlFor="fit-floor">Fit floor (fraction of peak)</Label>
              <Input
                id="fit-floor"
                type="number"
                step="0.01"
                value={fitFloor}
                onChange={(e) => setFitFloor(e.target.value)}
                className="font-mono"
              />
              <p className="text-xs text-muted-foreground">
                Points below this fraction of the peak current are excluded from the exponential fit
                (default 0.05).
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
              &ldquo;Load sample&rdquo; fills in a synthetic line scan (I(x) = exp(-x/2 µm), so the
              fit should recover a 2 µm diffusion length). This is sample INPUT data only — every
              result below is computed by the backend.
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
                <Zap className="mx-auto mb-4 h-12 w-12 opacity-20" />
                <p className="text-sm">
                  Paste a line scan (or load the sample) and click Analyze to see backend results.
                </p>
              </div>
            )}

            {isPending && (
              <div className="py-12 text-center text-muted-foreground">
                <Loader2 className="mx-auto mb-4 h-8 w-8 animate-spin" />
                <p className="text-sm">Fitting EBIC decay…</p>
              </div>
            )}

            {result && !isPending && (
              <div className="space-y-5">
                <div className="rounded-lg border p-4">
                  <p className="text-xs font-medium text-muted-foreground">
                    Diffusion length (minority carrier)
                  </p>
                  <p className="mt-1 text-3xl font-bold">
                    {result.diffusion_length_um.toFixed(3)} µm
                  </p>
                </div>

                <div className="grid grid-cols-2 gap-3">
                  <div className="rounded-lg border p-3">
                    <p className="text-xs font-medium text-muted-foreground">Fit R²</p>
                    <p className="mt-1 text-lg font-bold">{result.r_squared.toFixed(4)}</p>
                  </div>
                  <div className="rounded-lg border p-3">
                    <p className="text-xs font-medium text-muted-foreground">Junction position</p>
                    <p className="mt-1 text-lg font-bold">
                      {result.junction_position_um.toFixed(3)} µm
                    </p>
                  </div>
                </div>

                <p className="text-xs text-muted-foreground">
                  Fit points: {result.fit_points} · baseline subtracted:{' '}
                  {result.baseline_subtracted.toExponential(3)}
                </p>

                {lowFit && (
                  <div className="flex items-start gap-2 rounded-lg border border-amber-200 bg-amber-50 p-3 text-sm text-amber-800">
                    <AlertCircle className="mt-0.5 h-4 w-4 flex-shrink-0" />
                    <span>
                      Low fit quality (R² = {result.r_squared.toFixed(4)} &lt; 0.95). The decay may
                      be noisy or non-exponential; treat the diffusion length with caution.
                    </span>
                  </div>
                )}

                <div>
                  <p className="mb-2 text-sm font-medium">
                    EBIC line scan{' '}
                    <Badge variant="outline">junction @ {result.junction_position_um.toFixed(2)} µm</Badge>
                  </p>
                  <div className="h-64 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={chartData} margin={{ top: 5, right: 10, bottom: 20, left: 0 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
                        <XAxis
                          dataKey="distance"
                          type="number"
                          domain={['dataMin', 'dataMax']}
                          tick={{ fontSize: 11 }}
                          label={{ value: 'Distance (µm)', position: 'insideBottom', offset: -10, fontSize: 11 }}
                        />
                        <YAxis
                          tick={{ fontSize: 11 }}
                          label={{ value: 'Current', angle: -90, position: 'insideLeft', fontSize: 11 }}
                        />
                        <Tooltip
                          formatter={(value: number) => [value.toPrecision(4), 'Current']}
                          labelFormatter={(label: number) => `${label} µm`}
                        />
                        <Line
                          type="monotone"
                          dataKey="current"
                          stroke="#f97316"
                          dot={false}
                          strokeWidth={2}
                          isAnimationActive={false}
                        />
                        <ReferenceLine
                          x={result.junction_position_um}
                          stroke="#6366f1"
                          strokeDasharray="4 4"
                        />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              </div>
            )}
          </CardContent>
        </Card>
      </div>
    </div>
  )
}
