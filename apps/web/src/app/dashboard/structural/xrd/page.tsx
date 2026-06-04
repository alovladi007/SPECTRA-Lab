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
import { Atom, Loader2, Play, FlaskConical, AlertCircle } from 'lucide-react'
import {
  structuralAPI,
  getErrorMessage,
  type XRDResult,
  type XRDPeak,
} from '@/lib/api-client'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { Badge } from '@/components/ui/badge'
import { Label } from '@/components/ui/label'
import { Textarea } from '@/components/ui/textarea'
import { Input } from '@/components/ui/input'

interface ParsedPattern {
  two_theta: number[]
  intensity: number[]
}

// Common X-ray source wavelengths (Kα1, Å). Cu is the default lab source.
const WAVELENGTH_PRESETS: { label: string; value: number }[] = [
  { label: 'Cu Kα1 (1.5406 Å)', value: 1.5406 },
  { label: 'Co Kα1 (1.7890 Å)', value: 1.789 },
  { label: 'Mo Kα1 (0.7107 Å)', value: 0.7107 },
]

// Parse a pasted "two_theta, intensity" table into two parallel numeric arrays.
// Tolerant of comma OR whitespace separators; skips blank / header / non-numeric
// lines so a pasted CSV with a header row still works.
function parsePattern(text: string): ParsedPattern {
  const two_theta: number[] = []
  const intensity: number[] = []
  for (const rawLine of text.split('\n')) {
    const line = rawLine.trim()
    if (!line || line.startsWith('#')) continue
    const parts = line.split(/[,\s]+/).filter(Boolean)
    if (parts.length < 2) continue
    const tt = Number(parts[0])
    const i = Number(parts[1])
    if (!Number.isFinite(tt) || !Number.isFinite(i)) continue
    two_theta.push(tt)
    intensity.push(i)
  }
  return { two_theta, intensity }
}

// Build a realistic synthetic silicon-powder diffraction pattern to use as
// convenient INPUT. Deterministic, physically motivated (NOT a random "result"):
// Gaussian Bragg reflections at the characteristic Si 2θ positions for Cu Kα —
// 28.44° (111), 47.30° (220), 56.12° (311) — on a small constant background.
// 2θ swept 20–80° at a 0.1° step (≈601 points). No Math.random anywhere.
function buildSamplePattern(): string {
  const lines: string[] = []
  const reflections: { center: number; height: number; width: number }[] = [
    { center: 28.44, height: 1000, width: 0.18 }, // Si (111)
    { center: 47.3, height: 600, width: 0.2 }, // Si (220)
    { center: 56.12, height: 350, width: 0.22 }, // Si (311)
  ]
  for (let tt = 20; tt <= 80 + 1e-9; tt += 0.1) {
    const twoTheta = Math.round(tt * 100) / 100
    let counts = 15 // small flat background
    for (const r of reflections) {
      counts += r.height * Math.exp(-((twoTheta - r.center) ** 2) / (2 * r.width ** 2))
    }
    lines.push(`${twoTheta.toFixed(2)}, ${counts.toFixed(1)}`)
  }
  return lines.join('\n')
}

export default function XRDPage() {
  const [input, setInput] = useState('')
  const [wavelength, setWavelength] = useState('1.5406')

  const [result, setResult] = useState<XRDResult | null>(null)
  const [twoThetaValues, setTwoThetaValues] = useState<number[]>([])
  const [intensityValues, setIntensityValues] = useState<number[]>([])
  const [isPending, setIsPending] = useState(false)
  const [error, setError] = useState<unknown>(null)

  const handleAnalyze = async () => {
    setError(null)
    const parsed = parsePattern(input)
    if (parsed.two_theta.length < 5) {
      setError(
        new Error(
          'Need at least 5 valid "2θ, intensity" data points. Paste a pattern or click "Load sample".',
        ),
      )
      return
    }
    const wl = Number(wavelength)
    setIsPending(true)
    try {
      const res = await structuralAPI.analyzeXrd({
        two_theta: parsed.two_theta,
        intensity: parsed.intensity,
        wavelength_angstrom: Number.isFinite(wl) && wl > 0 ? wl : undefined,
      })
      setResult(res)
      setTwoThetaValues(parsed.two_theta)
      setIntensityValues(parsed.intensity)
    } catch (e) {
      setResult(null)
      setError(e)
    } finally {
      setIsPending(false)
    }
  }

  const handleLoadSample = () => {
    setInput(buildSamplePattern())
    setError(null)
  }

  // Plot the INPUT pattern (intensity vs 2θ); detected peaks are overlaid as
  // ReferenceLines at their backend-computed two_theta positions.
  const chartData = useMemo(() => {
    return twoThetaValues.map((tt, i) => ({
      twoTheta: tt,
      intensity: intensityValues[i] ?? 0,
    }))
  }, [twoThetaValues, intensityValues])

  const peakCount = result?.peak_count ?? 0
  const peaks: XRDPeak[] = result?.peaks ?? []
  const meanSize = result?.crystallite_size_nm.mean_size ?? 0
  const stdSize = result?.crystallite_size_nm.std_size ?? 0
  const crystalliteLabel =
    meanSize === 0 ? '—' : `${meanSize.toFixed(1)} ± ${stdSize.toFixed(1)} nm`

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex items-center gap-4">
        <div className="w-12 h-12 bg-gradient-to-br from-sky-500 to-indigo-500 rounded-xl flex items-center justify-center">
          <Atom className="w-6 h-6 text-white" />
        </div>
        <div>
          <h1 className="text-3xl font-bold text-gray-900">X-Ray Diffraction (XRD)</h1>
          <p className="text-gray-600 mt-1">
            scipy peak detection, Bragg&apos;s-law d-spacing and Scherrer crystallite sizing —
            computed by the analysis backend.
          </p>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Input panel */}
        <Card>
          <CardHeader>
            <CardTitle>Diffraction Pattern Input</CardTitle>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="space-y-2">
              <Label htmlFor="wavelength">X-ray wavelength (Å)</Label>
              <Input
                id="wavelength"
                type="number"
                step="0.0001"
                min="0"
                value={wavelength}
                onChange={(e) => setWavelength(e.target.value)}
                className="font-mono text-sm"
              />
              <div className="flex flex-wrap gap-2">
                {WAVELENGTH_PRESETS.map((p) => (
                  <Button
                    key={p.value}
                    type="button"
                    variant="outline"
                    size="sm"
                    onClick={() => setWavelength(String(p.value))}
                    className="text-xs"
                  >
                    {p.label}
                  </Button>
                ))}
              </div>
            </div>

            <div className="space-y-2">
              <Label htmlFor="pattern">Pattern data (2θ, intensity per line)</Label>
              <Textarea
                id="pattern"
                value={input}
                onChange={(e) => setInput(e.target.value)}
                placeholder={'20.00, 15.0\n20.10, 15.1\n20.20, 15.0\n…'}
                rows={12}
                className="font-mono text-xs"
              />
              <p className="text-xs text-muted-foreground">
                Paste CSV or whitespace-separated values, one point per line. Comma or whitespace
                separators are both accepted; blank and non-numeric lines are ignored.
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
              &ldquo;Load sample&rdquo; fills in a synthetic silicon-powder pattern (Bragg peaks near
              28.44°, 47.30° and 56.12° 2θ for Cu Kα). This is sample INPUT data only — every result
              below is computed by the backend.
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
                <Atom className="mx-auto mb-4 h-12 w-12 opacity-20" />
                <p className="text-sm">
                  Paste a diffraction pattern (or load the sample) and click Analyze to see backend
                  results.
                </p>
              </div>
            )}

            {isPending && (
              <div className="py-12 text-center text-muted-foreground">
                <Loader2 className="mx-auto mb-4 h-8 w-8 animate-spin" />
                <p className="text-sm">Analyzing diffraction pattern…</p>
              </div>
            )}

            {result && !isPending && (
              <div className="space-y-5">
                <div className="grid grid-cols-2 gap-3">
                  <div className="rounded-lg border bg-muted/30 p-3">
                    <p className="text-xs font-medium text-muted-foreground">Crystallite size</p>
                    <p className="mt-1 text-xl font-semibold">{crystalliteLabel}</p>
                    <p className="text-xs text-muted-foreground">Scherrer (mean ± std)</p>
                  </div>
                  <div className="rounded-lg border bg-muted/30 p-3">
                    <p className="text-xs font-medium text-muted-foreground">Detected peaks</p>
                    <div className="mt-1 flex items-center gap-2">
                      <span className="text-xl font-semibold">{peakCount}</span>
                      <Badge variant="outline">λ = {result.wavelength_angstrom} Å</Badge>
                    </div>
                  </div>
                </div>

                <div>
                  <p className="mb-2 text-sm font-medium">Diffraction pattern (input)</p>
                  <div className="h-64 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={chartData} margin={{ top: 5, right: 10, bottom: 20, left: 0 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
                        <XAxis
                          dataKey="twoTheta"
                          type="number"
                          domain={['dataMin', 'dataMax']}
                          tick={{ fontSize: 11 }}
                          label={{
                            value: '2θ (degrees)',
                            position: 'insideBottom',
                            offset: -10,
                            fontSize: 11,
                          }}
                        />
                        <YAxis
                          tick={{ fontSize: 11 }}
                          label={{
                            value: 'Intensity',
                            angle: -90,
                            position: 'insideLeft',
                            fontSize: 11,
                          }}
                        />
                        <Tooltip
                          formatter={(value: number) => [value.toFixed(1), 'Intensity']}
                          labelFormatter={(label: number) => `2θ = ${Number(label).toFixed(2)}°`}
                        />
                        <Line
                          type="monotone"
                          dataKey="intensity"
                          stroke="#6366f1"
                          dot={false}
                          strokeWidth={2}
                          isAnimationActive={false}
                        />
                        {peaks.map((p, i) => (
                          <ReferenceLine
                            key={i}
                            x={p.two_theta}
                            stroke="#ef4444"
                            strokeDasharray="4 4"
                          />
                        ))}
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                <div>
                  <p className="mb-2 text-sm font-medium">Peak list</p>
                  {peaks.length === 0 ? (
                    <p className="text-sm text-muted-foreground">No peaks detected.</p>
                  ) : (
                    <div className="overflow-x-auto">
                      <table className="w-full text-sm">
                        <thead className="border-b text-left">
                          <tr>
                            <th className="pb-2 font-medium text-muted-foreground">2θ (°)</th>
                            <th className="pb-2 font-medium text-muted-foreground">d-spacing (Å)</th>
                            <th className="pb-2 font-medium text-muted-foreground">FWHM (°)</th>
                            <th className="pb-2 font-medium text-muted-foreground">Intensity</th>
                          </tr>
                        </thead>
                        <tbody>
                          {peaks.map((p, i) => (
                            <tr key={i} className="border-b last:border-0">
                              <td className="py-2 font-mono">{p.two_theta.toFixed(2)}</td>
                              <td className="py-2 font-mono">{p.d_spacing.toFixed(4)}</td>
                              <td className="py-2 font-mono">{p.fwhm.toFixed(3)}</td>
                              <td className="py-2 font-mono">{p.intensity.toFixed(1)}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>
              </div>
            )}
          </CardContent>
        </Card>
      </div>
    </div>
  )
}
