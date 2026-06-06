'use client'

import { useMemo, useState } from 'react'
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
} from 'recharts'
import { Layers, Loader2, Play, FlaskConical, AlertCircle } from 'lucide-react'
import { opticalAPI, getErrorMessage, type EllipsometryResult } from '@/lib/api-client'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { Badge } from '@/components/ui/badge'
import { Label } from '@/components/ui/label'
import { Input } from '@/components/ui/input'
import { Textarea } from '@/components/ui/textarea'

interface ParsedScan {
  wavelength_nm: number[]
  psi_deg: number[]
  delta_deg: number[]
}

// Parse a pasted "wavelength_nm, psi_deg, delta_deg" table into three parallel
// numeric arrays. Tolerant of comma OR whitespace separators; skips blank /
// comment / non-numeric lines so a pasted CSV with a header row still works.
function parseScan(text: string): ParsedScan {
  const wavelength_nm: number[] = []
  const psi_deg: number[] = []
  const delta_deg: number[] = []
  for (const rawLine of text.split('\n')) {
    const line = rawLine.trim()
    if (!line || line.startsWith('#')) continue
    const parts = line.split(/[,\s]+/).filter(Boolean)
    if (parts.length < 3) continue
    const wl = Number(parts[0])
    const psi = Number(parts[1])
    const delta = Number(parts[2])
    if (!Number.isFinite(wl) || !Number.isFinite(psi) || !Number.isFinite(delta)) continue
    wavelength_nm.push(wl)
    psi_deg.push(psi)
    delta_deg.push(delta)
  }
  return { wavelength_nm, psi_deg, delta_deg }
}

// Deterministic sample scan (NO Math.random) — a small silicon-like dispersion.
// Each row is INPUT data: wavelength_nm, psi_deg, delta_deg. The backend does the
// exact two-phase (bulk) inversion to recover the pseudo-dielectric function and
// pseudo optical constants n, k.
const SAMPLE_ROWS: [number, number, number][] = [
  [400, 13.5, 152.0],
  [500, 16.2, 145.5],
  [633, 18.9, 138.0],
  [800, 21.0, 131.0],
  [1000, 22.4, 126.0],
]

function buildSampleScan(): string {
  return SAMPLE_ROWS.map(([wl, psi, delta]) => `${wl}, ${psi}, ${delta}`).join('\n')
}

export default function EllipsometryPage() {
  const [input, setInput] = useState('')
  const [angle, setAngle] = useState('70')

  const [result, setResult] = useState<EllipsometryResult | null>(null)
  const [isPending, setIsPending] = useState(false)
  const [error, setError] = useState<unknown>(null)

  const handleAnalyze = async () => {
    setError(null)
    const parsed = parseScan(input)
    if (parsed.psi_deg.length < 1) {
      setError(
        new Error(
          'Need at least 1 valid "wavelength, Ψ, Δ" data point. Paste a scan or click "Load sample".',
        ),
      )
      return
    }
    if (parsed.psi_deg.length !== parsed.delta_deg.length) {
      setError(new Error('Ψ and Δ must have the same number of values.'))
      return
    }
    const aoi = Number(angle)
    if (!Number.isFinite(aoi)) {
      setError(new Error('Angle of incidence must be a number.'))
      return
    }
    setIsPending(true)
    try {
      const res = await opticalAPI.analyzeEllipsometry({
        psi_deg: parsed.psi_deg,
        delta_deg: parsed.delta_deg,
        angle_of_incidence_deg: aoi,
        wavelength_nm: parsed.wavelength_nm,
      })
      setResult(res)
    } catch (e) {
      setResult(null)
      setError(e)
    } finally {
      setIsPending(false)
    }
  }

  const handleLoadSample = () => {
    setInput(buildSampleScan())
    setAngle('70')
    setError(null)
  }

  // Zip the backend-derived optical constants with the wavelength axis (falling
  // back to the sample index when the backend returns no wavelength grid).
  const chartData = useMemo(() => {
    if (!result) return []
    return result.n.map((nValue, i) => ({
      x: result.wavelength_nm?.[i] ?? i,
      n: nValue,
      k: result.k[i],
      eps1: result.eps1[i],
      eps2: result.eps2[i],
    }))
  }, [result])

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex items-center gap-4">
        <div className="w-12 h-12 bg-gradient-to-br from-violet-500 to-indigo-500 rounded-xl flex items-center justify-center">
          <Layers className="w-6 h-6 text-white" />
        </div>
        <div>
          <h1 className="text-3xl font-bold text-gray-900">Spectroscopic Ellipsometry</h1>
          <p className="text-gray-600 mt-1">
            Exact two-phase (bulk) inversion of Ψ/Δ into the pseudo-dielectric function ⟨ε⟩ and
            pseudo optical constants n, k — computed by the analysis backend.
          </p>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Input panel */}
        <Card>
          <CardHeader>
            <CardTitle>Scan Input</CardTitle>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="space-y-2">
              <Label htmlFor="scan">Scan data (wavelength, Ψ, Δ per line)</Label>
              <Textarea
                id="scan"
                value={input}
                onChange={(e) => setInput(e.target.value)}
                placeholder={'400, 13.5, 152.0\n500, 16.2, 145.5\n633, 18.9, 138.0\n…'}
                rows={12}
                className="font-mono text-xs"
              />
              <p className="text-xs text-muted-foreground">
                One point per line as wavelength (nm), Ψ (°), Δ (°). Comma or whitespace separators
                are both accepted; blank and non-numeric lines are ignored.
              </p>
            </div>

            <div className="grid grid-cols-2 gap-4">
              <div className="space-y-2">
                <Label htmlFor="aoi">Angle of incidence (°)</Label>
                <Input
                  id="aoi"
                  type="number"
                  value={angle}
                  onChange={(e) => setAngle(e.target.value)}
                  placeholder="70"
                />
              </div>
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
              &ldquo;Load sample&rdquo; fills in a small silicon-like Ψ/Δ dispersion at 70°. This is
              sample INPUT data only — every result below is computed by the backend.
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
                <Layers className="mx-auto mb-4 h-12 w-12 opacity-20" />
                <p className="text-sm">
                  Paste a Ψ/Δ scan (or load the sample) and click Analyze to see backend results.
                </p>
              </div>
            )}

            {isPending && (
              <div className="py-12 text-center text-muted-foreground">
                <Loader2 className="mx-auto mb-4 h-8 w-8 animate-spin" />
                <p className="text-sm">Inverting Ψ/Δ…</p>
              </div>
            )}

            {result && !isPending && (
              <div className="space-y-5">
                <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                  <div className="rounded-lg border p-3">
                    <p className="text-xs font-medium text-muted-foreground">Mean n</p>
                    <p className="mt-1 text-lg font-bold">{result.summary.n_mean.toFixed(3)}</p>
                  </div>
                  <div className="rounded-lg border p-3">
                    <p className="text-xs font-medium text-muted-foreground">Mean k</p>
                    <p className="mt-1 text-lg font-bold">{result.summary.k_mean.toFixed(4)}</p>
                  </div>
                  <div className="rounded-lg border p-3">
                    <p className="text-xs font-medium text-muted-foreground">Mean ε₁</p>
                    <p className="mt-1 text-lg font-bold">{result.summary.eps1_mean.toFixed(3)}</p>
                  </div>
                  <div className="rounded-lg border p-3">
                    <p className="text-xs font-medium text-muted-foreground">Mean ε₂</p>
                    <p className="mt-1 text-lg font-bold">{result.summary.eps2_mean.toFixed(3)}</p>
                  </div>
                </div>

                <div className="flex flex-wrap items-center gap-2 text-sm">
                  <Badge variant="outline">AOI: {result.angle_of_incidence_deg}°</Badge>
                  <Badge variant="outline">{result.n_points} points</Badge>
                  <Badge variant="outline">
                    {result.wavelength_nm ? 'spectroscopic' : 'single-λ / index'}
                  </Badge>
                </div>

                <div>
                  <p className="mb-2 text-sm font-medium">Optical constants n, k</p>
                  <div className="h-64 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={chartData} margin={{ top: 5, right: 10, bottom: 20, left: 0 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
                        <XAxis
                          dataKey="x"
                          type="number"
                          domain={['dataMin', 'dataMax']}
                          tick={{ fontSize: 11 }}
                          label={{ value: 'Wavelength (nm)', position: 'insideBottom', offset: -10, fontSize: 11 }}
                        />
                        <YAxis tick={{ fontSize: 11 }} />
                        <Tooltip
                          formatter={(value: number, name: string) => [value.toFixed(4), name]}
                          labelFormatter={(label: number) => `${label}`}
                        />
                        <Legend />
                        <Line type="monotone" dataKey="n" stroke="#6366f1" dot={false} strokeWidth={2} isAnimationActive={false} />
                        <Line type="monotone" dataKey="k" stroke="#f97316" dot={false} strokeWidth={2} isAnimationActive={false} />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                <div>
                  <p className="mb-2 text-sm font-medium">Pseudo-dielectric function ε₁, ε₂</p>
                  <div className="h-64 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={chartData} margin={{ top: 5, right: 10, bottom: 20, left: 0 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
                        <XAxis
                          dataKey="x"
                          type="number"
                          domain={['dataMin', 'dataMax']}
                          tick={{ fontSize: 11 }}
                          label={{ value: 'Wavelength (nm)', position: 'insideBottom', offset: -10, fontSize: 11 }}
                        />
                        <YAxis tick={{ fontSize: 11 }} />
                        <Tooltip
                          formatter={(value: number, name: string) => [value.toFixed(4), name]}
                          labelFormatter={(label: number) => `${label}`}
                        />
                        <Legend />
                        <Line type="monotone" dataKey="eps1" stroke="#10b981" dot={false} strokeWidth={2} isAnimationActive={false} />
                        <Line type="monotone" dataKey="eps2" stroke="#ef4444" dot={false} strokeWidth={2} isAnimationActive={false} />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                <div>
                  <p className="mb-2 text-sm font-medium">Per-wavelength results</p>
                  <div className="overflow-x-auto">
                    <table className="w-full text-sm">
                      <thead className="border-b text-left">
                        <tr>
                          <th className="pb-2 font-medium text-muted-foreground">λ (nm)</th>
                          <th className="pb-2 font-medium text-muted-foreground">n</th>
                          <th className="pb-2 font-medium text-muted-foreground">k</th>
                          <th className="pb-2 font-medium text-muted-foreground">ε₁</th>
                          <th className="pb-2 font-medium text-muted-foreground">ε₂</th>
                        </tr>
                      </thead>
                      <tbody>
                        {chartData.map((row, i) => (
                          <tr key={i} className="border-b last:border-0">
                            <td className="py-2 font-mono">
                              {result.wavelength_nm ? row.x.toFixed(0) : i}
                            </td>
                            <td className="py-2 font-mono">{row.n.toFixed(3)}</td>
                            <td className="py-2 font-mono">{row.k.toFixed(4)}</td>
                            <td className="py-2 font-mono">{row.eps1.toFixed(3)}</td>
                            <td className="py-2 font-mono">{row.eps2.toFixed(3)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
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
