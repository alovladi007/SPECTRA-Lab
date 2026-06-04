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
import { Waves, Loader2, Play, FlaskConical, AlertCircle } from 'lucide-react'
import {
  opticalAPI,
  getErrorMessage,
  type PeakSpectrumResult,
  type SpectralPeak,
} from '@/lib/api-client'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { Badge } from '@/components/ui/badge'
import { Label } from '@/components/ui/label'
import { Textarea } from '@/components/ui/textarea'

interface ParsedSpectrum {
  x: number[]
  intensity: number[]
}

// Parse a pasted "wavenumber, intensity" table into two parallel numeric arrays.
// Tolerant of comma OR whitespace separators; skips blank / header / non-numeric
// lines so a pasted CSV with a header row still works.
function parseSpectrum(text: string): ParsedSpectrum {
  const x: number[] = []
  const intensity: number[] = []
  for (const rawLine of text.split('\n')) {
    const line = rawLine.trim()
    if (!line || line.startsWith('#')) continue
    const parts = line.split(/[,\s]+/).filter(Boolean)
    if (parts.length < 2) continue
    const wn = Number(parts[0])
    const i = Number(parts[1])
    if (!Number.isFinite(wn) || !Number.isFinite(i)) continue
    x.push(wn)
    intensity.push(i)
  }
  return { x, intensity }
}

// Build a realistic synthetic FTIR absorbance spectrum to use as convenient INPUT.
// Deterministic, physically motivated (NOT a random "result"): Gaussian absorption
// bands at characteristic wavenumbers — ~1050 (C-O stretch), ~1650 (C=O / amide),
// ~2900 cm⁻¹ (C-H stretch) — on a small baseline. No Math.random anywhere.
function buildSampleSpectrum(): string {
  const lines: string[] = []
  const bands: { center: number; height: number; width: number }[] = [
    { center: 1050, height: 0.9, width: 40 },
    { center: 1650, height: 0.7, width: 35 },
    { center: 2900, height: 0.6, width: 60 },
  ]
  for (let wn = 400; wn <= 4000; wn += 4) {
    let absorbance = 0.02
    for (const b of bands) {
      absorbance += b.height * Math.exp(-((wn - b.center) ** 2) / (2 * b.width ** 2))
    }
    lines.push(`${wn}, ${absorbance.toFixed(4)}`)
  }
  return lines.join('\n')
}

export default function FTIRPage() {
  const [input, setInput] = useState('')

  const [result, setResult] = useState<PeakSpectrumResult | null>(null)
  const [xValues, setXValues] = useState<number[]>([])
  const [isPending, setIsPending] = useState(false)
  const [error, setError] = useState<unknown>(null)

  const handleAnalyze = async () => {
    setError(null)
    const parsed = parseSpectrum(input)
    if (parsed.x.length < 5) {
      setError(
        new Error(
          'Need at least 5 valid "wavenumber, intensity" data points. Paste a spectrum or click "Load sample".',
        ),
      )
      return
    }
    setIsPending(true)
    try {
      const res = await opticalAPI.analyzeFtir({
        x: parsed.x,
        intensity: parsed.intensity,
      })
      setResult(res)
      setXValues(parsed.x)
    } catch (e) {
      setResult(null)
      setError(e)
    } finally {
      setIsPending(false)
    }
  }

  const handleLoadSample = () => {
    setInput(buildSampleSpectrum())
    setError(null)
  }

  // Pair the real backend baseline-corrected intensity with the input x for the chart.
  const chartData = useMemo(() => {
    if (!result) return []
    return result.baseline_corrected.map((y, i) => ({
      x: xValues[i] ?? i,
      intensity: y,
    }))
  }, [result, xValues])

  const peakCount = result?.peak_count ?? 0
  const peaks: SpectralPeak[] = result?.peaks ?? []
  const xLabel = result?.x_label ?? 'Wavenumber (cm⁻¹)'

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex items-center gap-4">
        <div className="w-12 h-12 bg-gradient-to-br from-amber-500 to-orange-500 rounded-xl flex items-center justify-center">
          <Waves className="w-6 h-6 text-white" />
        </div>
        <div>
          <h1 className="text-3xl font-bold text-gray-900">FTIR Spectroscopy</h1>
          <p className="text-gray-600 mt-1">
            Rolling-min baseline correction and peak detection — computed by the analysis backend.
          </p>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Input panel */}
        <Card>
          <CardHeader>
            <CardTitle>Spectrum Input</CardTitle>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="space-y-2">
              <Label htmlFor="spectrum">Spectrum data (wavenumber, intensity per line)</Label>
              <Textarea
                id="spectrum"
                value={input}
                onChange={(e) => setInput(e.target.value)}
                placeholder={'400, 0.02\n404, 0.02\n408, 0.03\n…'}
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
              &ldquo;Load sample&rdquo; fills in a synthetic FTIR spectrum (bands near 1050, 1650 and
              2900 cm⁻¹). This is sample INPUT data only — every result below is computed by the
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
                <Waves className="mx-auto mb-4 h-12 w-12 opacity-20" />
                <p className="text-sm">
                  Paste a spectrum (or load the sample) and click Analyze to see backend results.
                </p>
              </div>
            )}

            {isPending && (
              <div className="py-12 text-center text-muted-foreground">
                <Loader2 className="mx-auto mb-4 h-8 w-8 animate-spin" />
                <p className="text-sm">Analyzing spectrum…</p>
              </div>
            )}

            {result && !isPending && (
              <div className="space-y-5">
                <div className="flex items-center gap-2">
                  <span className="text-sm font-medium">Detected peaks</span>
                  <Badge variant="outline">{peakCount}</Badge>
                </div>

                <div>
                  <p className="mb-2 text-sm font-medium">Baseline-corrected spectrum</p>
                  <div className="h-64 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={chartData} margin={{ top: 5, right: 10, bottom: 20, left: 0 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
                        <XAxis
                          dataKey="x"
                          type="number"
                          domain={['dataMin', 'dataMax']}
                          tick={{ fontSize: 11 }}
                          label={{ value: xLabel, position: 'insideBottom', offset: -10, fontSize: 11 }}
                        />
                        <YAxis
                          tick={{ fontSize: 11 }}
                          label={{ value: 'Intensity', angle: -90, position: 'insideLeft', fontSize: 11 }}
                        />
                        <Tooltip
                          formatter={(value: number) => [value.toFixed(4), 'Intensity']}
                          labelFormatter={(label: number) => `${label}`}
                        />
                        <Line
                          type="monotone"
                          dataKey="intensity"
                          stroke="#f59e0b"
                          dot={false}
                          strokeWidth={2}
                          isAnimationActive={false}
                        />
                        {peaks.map((p, i) => (
                          <ReferenceLine
                            key={i}
                            x={p.x}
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
                            <th className="pb-2 font-medium text-muted-foreground">{xLabel}</th>
                            <th className="pb-2 font-medium text-muted-foreground">Height</th>
                            <th className="pb-2 font-medium text-muted-foreground">Prominence</th>
                            <th className="pb-2 font-medium text-muted-foreground">FWHM</th>
                          </tr>
                        </thead>
                        <tbody>
                          {peaks.map((p, i) => (
                            <tr key={i} className="border-b last:border-0">
                              <td className="py-2 font-mono">{p.x.toFixed(1)}</td>
                              <td className="py-2 font-mono">{p.height.toFixed(4)}</td>
                              <td className="py-2 font-mono">{p.prominence.toFixed(4)}</td>
                              <td className="py-2 font-mono">{p.fwhm.toFixed(2)}</td>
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
