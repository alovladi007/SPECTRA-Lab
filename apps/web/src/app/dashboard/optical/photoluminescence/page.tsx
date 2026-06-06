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
import { Sparkles, Loader2, Play, FlaskConical, AlertCircle } from 'lucide-react'
import {
  opticalAPI,
  getErrorMessage,
  type PLResult,
  type PLPeak,
} from '@/lib/api-client'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { Badge } from '@/components/ui/badge'
import { Label } from '@/components/ui/label'
import { Textarea } from '@/components/ui/textarea'

interface ParsedSpectrum {
  wavelength_nm: number[]
  intensity: number[]
}

// Parse a pasted "wavelength_nm, intensity" table into two parallel numeric
// arrays. Tolerant of comma OR whitespace separators; skips blank / header /
// non-numeric lines so a pasted CSV with a header row still works.
function parseSpectrum(text: string): ParsedSpectrum {
  const wavelength_nm: number[] = []
  const intensity: number[] = []
  for (const rawLine of text.split('\n')) {
    const line = rawLine.trim()
    if (!line || line.startsWith('#')) continue
    const parts = line.split(/[,\s]+/).filter(Boolean)
    if (parts.length < 2) continue
    const wl = Number(parts[0])
    const i = Number(parts[1])
    if (!Number.isFinite(wl) || !Number.isFinite(i)) continue
    wavelength_nm.push(wl)
    intensity.push(i)
  }
  return { wavelength_nm, intensity }
}

// Build a realistic synthetic photoluminescence emission spectrum to use as
// convenient INPUT. Deterministic, physically motivated (NOT a random
// "result"): a GaAs-like dominant emission at 870 nm (~1.42 eV) plus a weaker
// emission band at 760 nm. No Math.random anywhere.
function buildSampleSpectrum(): string {
  const lines: string[] = []
  const start = 700
  const stop = 1000
  const steps = 1200
  const step = (stop - start) / steps
  for (let i = 0; i <= steps; i++) {
    const wl = start + i * step
    const intensity =
      100 * Math.exp(-0.5 * ((wl - 870) / 8) ** 2) +
      25 * Math.exp(-0.5 * ((wl - 760) / 6) ** 2)
    lines.push(`${wl.toFixed(2)}, ${intensity.toFixed(4)}`)
  }
  return lines.join('\n')
}

export default function PhotoluminescencePage() {
  const [input, setInput] = useState('')

  const [result, setResult] = useState<PLResult | null>(null)
  const [wavelengths, setWavelengths] = useState<number[]>([])
  const [isPending, setIsPending] = useState(false)
  const [error, setError] = useState<unknown>(null)

  const handleAnalyze = async () => {
    setError(null)
    const parsed = parseSpectrum(input)
    if (parsed.wavelength_nm.length < 5) {
      setError(
        new Error(
          'Need at least 5 valid "wavelength_nm, intensity" data points. Paste a spectrum or click "Load sample".',
        ),
      )
      return
    }
    setIsPending(true)
    try {
      const res = await opticalAPI.analyzePl({
        wavelength_nm: parsed.wavelength_nm,
        intensity: parsed.intensity,
      })
      setResult(res)
      setWavelengths(parsed.wavelength_nm)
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

  // Pair the real backend baseline-corrected intensity with the input
  // wavelengths for the chart.
  const chartData = useMemo(() => {
    if (!result) return []
    return result.baseline_corrected.map((y, i) => ({
      wavelength: wavelengths[i] ?? i,
      intensity: y,
    }))
  }, [result, wavelengths])

  const peakCount = result?.peak_count ?? 0
  const peaks: PLPeak[] = result?.peaks ?? []

  const dominantEnergyLabel =
    result?.dominant_emission_energy_ev != null
      ? `${result.dominant_emission_energy_ev.toFixed(3)} eV`
      : '—'
  const dominantWavelengthLabel =
    result?.dominant_peak_nm != null
      ? `Dominant peak at ${result.dominant_peak_nm.toFixed(1)} nm`
      : 'No dominant peak detected'

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex items-center gap-4">
        <div className="w-12 h-12 bg-gradient-to-br from-fuchsia-500 to-purple-500 rounded-xl flex items-center justify-center">
          <Sparkles className="w-6 h-6 text-white" />
        </div>
        <div>
          <h1 className="text-3xl font-bold text-gray-900">Photoluminescence Spectroscopy</h1>
          <p className="text-gray-600 mt-1">
            Baseline correction, emission peak detection, and per-peak emission energy (E = hc/λ) —
            computed by the analysis backend.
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
              <Label htmlFor="spectrum">Spectrum data (wavelength_nm, intensity per line)</Label>
              <Textarea
                id="spectrum"
                value={input}
                onChange={(e) => setInput(e.target.value)}
                placeholder={'700.00, 0.0001\n700.25, 0.0002\n700.50, 0.0003\n…'}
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
              &ldquo;Load sample&rdquo; fills in a synthetic PL emission spectrum (a GaAs-like
              dominant emission near 870 nm ≈ 1.42 eV plus a weaker band near 760 nm). This is sample
              INPUT data only — every result below is computed by the backend.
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
                <Sparkles className="mx-auto mb-4 h-12 w-12 opacity-20" />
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
                {/* Hero: dominant emission energy ≈ emission / band-gap energy */}
                <div className="rounded-lg border bg-gradient-to-br from-fuchsia-50 to-purple-50 p-4">
                  <p className="text-xs font-medium text-muted-foreground">
                    Dominant emission energy
                  </p>
                  <p className="mt-1 text-3xl font-bold text-purple-900">{dominantEnergyLabel}</p>
                  <p className="mt-1 text-xs text-muted-foreground">{dominantWavelengthLabel}</p>
                </div>

                <div className="flex items-center gap-2">
                  <span className="text-sm font-medium">Detected emission peaks</span>
                  <Badge variant="outline">{peakCount}</Badge>
                </div>

                <div>
                  <p className="mb-2 text-sm font-medium">Baseline-corrected emission spectrum</p>
                  <div className="h-64 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={chartData} margin={{ top: 5, right: 10, bottom: 20, left: 0 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
                        <XAxis
                          dataKey="wavelength"
                          type="number"
                          domain={['dataMin', 'dataMax']}
                          tick={{ fontSize: 11 }}
                          label={{ value: 'Wavelength (nm)', position: 'insideBottom', offset: -10, fontSize: 11 }}
                        />
                        <YAxis
                          tick={{ fontSize: 11 }}
                          label={{ value: 'Intensity', angle: -90, position: 'insideLeft', fontSize: 11 }}
                        />
                        <Tooltip
                          formatter={(value: number) => [value.toFixed(4), 'Intensity']}
                          labelFormatter={(label: number) => `${label} nm`}
                        />
                        <Line
                          type="monotone"
                          dataKey="intensity"
                          stroke="#a855f7"
                          dot={false}
                          strokeWidth={2}
                          isAnimationActive={false}
                        />
                        {peaks.map((p, i) => (
                          <ReferenceLine
                            key={i}
                            x={p.x}
                            stroke={
                              result.dominant_peak_nm != null && p.x === result.dominant_peak_nm
                                ? '#db2777'
                                : '#f97316'
                            }
                            strokeDasharray="4 4"
                          />
                        ))}
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                <div>
                  <p className="mb-2 text-sm font-medium">Emission peaks</p>
                  {peaks.length === 0 ? (
                    <p className="text-sm text-muted-foreground">No peaks detected.</p>
                  ) : (
                    <div className="overflow-x-auto">
                      <table className="w-full text-sm">
                        <thead className="border-b text-left">
                          <tr>
                            <th className="pb-2 font-medium text-muted-foreground">Wavelength (nm)</th>
                            <th className="pb-2 font-medium text-muted-foreground">Energy (eV)</th>
                            <th className="pb-2 font-medium text-muted-foreground">Height</th>
                            <th className="pb-2 font-medium text-muted-foreground">FWHM</th>
                          </tr>
                        </thead>
                        <tbody>
                          {peaks.map((p, i) => (
                            <tr key={i} className="border-b last:border-0">
                              <td className="py-2 font-mono">{p.x.toFixed(2)}</td>
                              <td className="py-2 font-mono">
                                {p.energy_ev != null ? p.energy_ev.toFixed(4) : '—'}
                              </td>
                              <td className="py-2 font-mono">{p.height.toFixed(4)}</td>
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
