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
import { Activity, Loader2, Play, FlaskConical, AlertCircle } from 'lucide-react'
import {
  opticalAPI,
  getErrorMessage,
  type UVVisResult,
  type SpectralPeak,
} from '@/lib/api-client'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { Badge } from '@/components/ui/badge'
import { Label } from '@/components/ui/label'
import { Textarea } from '@/components/ui/textarea'
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select'

type SignalType = 'transmittance' | 'absorbance' | 'reflectance'
type Transition = 'direct' | 'indirect'

interface ParsedSpectrum {
  wavelength_nm: number[]
  signal: number[]
}

// Parse a pasted "wavelength, signal" table into two parallel numeric arrays.
// Tolerant of comma OR whitespace separators; skips blank / header / non-numeric
// lines so a pasted CSV with a header row still works.
function parseSpectrum(text: string): ParsedSpectrum {
  const wavelength_nm: number[] = []
  const signal: number[] = []
  for (const rawLine of text.split('\n')) {
    const line = rawLine.trim()
    if (!line || line.startsWith('#')) continue
    const parts = line.split(/[,\s]+/).filter(Boolean)
    if (parts.length < 2) continue
    const wl = Number(parts[0])
    const sig = Number(parts[1])
    if (!Number.isFinite(wl) || !Number.isFinite(sig)) continue
    wavelength_nm.push(wl)
    signal.push(sig)
  }
  return { wavelength_nm, signal }
}

// Build a realistic synthetic absorbance spectrum to use as convenient INPUT.
// Deterministic, physically motivated (NOT a random "result"): a sharp
// absorption edge near 520 nm (so the Tauc fit recovers a ~2.4 eV direct gap)
// plus a Gaussian absorption band near 650 nm. No Math.random anywhere.
function buildSampleSpectrum(): string {
  const lines: string[] = []
  const edgeNm = 520 // absorption edge -> ~2.38 eV (1239.84 / 520)
  const peakNm = 650 // Gaussian absorption band
  const peakWidth = 22 // nm (sigma)
  for (let wl = 300; wl <= 900; wl += 5) {
    // Smooth absorption edge: high absorbance below the edge, low above it.
    const edge = 1.4 / (1 + Math.exp((wl - edgeNm) / 12))
    // Gaussian peak riding on top of the baseline above the edge.
    const gauss = 0.6 * Math.exp(-((wl - peakNm) ** 2) / (2 * peakWidth ** 2))
    const baseline = 0.04
    const absorbance = baseline + edge + gauss
    lines.push(`${wl}, ${absorbance.toFixed(4)}`)
  }
  return lines.join('\n')
}

export default function UVVisNIRPage() {
  const [input, setInput] = useState('')
  const [signalType, setSignalType] = useState<SignalType>('absorbance')
  const [transition, setTransition] = useState<Transition>('direct')

  const [result, setResult] = useState<UVVisResult | null>(null)
  const [wavelengths, setWavelengths] = useState<number[]>([])
  const [isPending, setIsPending] = useState(false)
  const [error, setError] = useState<unknown>(null)

  const handleAnalyze = async () => {
    setError(null)
    const parsed = parseSpectrum(input)
    if (parsed.wavelength_nm.length < 5) {
      setError(
        new Error(
          'Need at least 5 valid "wavelength, signal" data points. Paste a spectrum or click "Load sample".',
        ),
      )
      return
    }
    setIsPending(true)
    try {
      const res = await opticalAPI.analyzeUvVis({
        wavelength_nm: parsed.wavelength_nm,
        signal: parsed.signal,
        signal_type: signalType,
        compute_band_gap: true,
        transition,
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

  // Pair the real backend absorbance with the input wavelengths for the chart.
  const chartData = useMemo(() => {
    if (!result) return []
    return result.absorbance.map((a, i) => ({
      wavelength: wavelengths[i] ?? i,
      absorbance: a,
    }))
  }, [result, wavelengths])

  const peakCount = result?.peak_count ?? 0
  const peaks: SpectralPeak[] = result?.peaks ?? []

  const bandGapLabel = result?.band_gap
    ? `${result.band_gap.band_gap_ev.toFixed(3)} eV (${result.band_gap.transition})`
    : '—'
  const lambdaMaxLabel =
    result?.lambda_max_nm != null ? `${result.lambda_max_nm.toFixed(1)} nm` : '—'

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex items-center gap-4">
        <div className="w-12 h-12 bg-gradient-to-br from-violet-500 to-indigo-500 rounded-xl flex items-center justify-center">
          <Activity className="w-6 h-6 text-white" />
        </div>
        <div>
          <h1 className="text-3xl font-bold text-gray-900">UV-Vis-NIR Spectroscopy</h1>
          <p className="text-gray-600 mt-1">
            Beer-Lambert conversion, peak detection, and Tauc band-gap fitting — computed by the
            analysis backend.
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
              <Label htmlFor="spectrum">Spectrum data (wavelength, signal per line)</Label>
              <Textarea
                id="spectrum"
                value={input}
                onChange={(e) => setInput(e.target.value)}
                placeholder={'300, 0.04\n305, 0.05\n310, 0.06\n…'}
                rows={12}
                className="font-mono text-xs"
              />
              <p className="text-xs text-muted-foreground">
                Paste CSV or whitespace-separated values, one point per line. Comma or whitespace
                separators are both accepted; blank and non-numeric lines are ignored.
              </p>
            </div>

            <div className="grid grid-cols-2 gap-4">
              <div className="space-y-2">
                <Label>Signal type</Label>
                <Select
                  value={signalType}
                  onValueChange={(v) => setSignalType(v as SignalType)}
                >
                  <SelectTrigger>
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="transmittance">Transmittance</SelectItem>
                    <SelectItem value="absorbance">Absorbance</SelectItem>
                    <SelectItem value="reflectance">Reflectance</SelectItem>
                  </SelectContent>
                </Select>
              </div>

              <div className="space-y-2">
                <Label>Tauc transition</Label>
                <Select
                  value={transition}
                  onValueChange={(v) => setTransition(v as Transition)}
                >
                  <SelectTrigger>
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="direct">Direct</SelectItem>
                    <SelectItem value="indirect">Indirect</SelectItem>
                  </SelectContent>
                </Select>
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
              &ldquo;Load sample&rdquo; fills in a synthetic example spectrum (absorption edge near
              520 nm + a band near 650 nm). This is sample INPUT data only — every result below is
              computed by the backend.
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
                <div className="grid grid-cols-3 gap-3">
                  <div className="rounded-lg border p-3">
                    <p className="text-xs font-medium text-muted-foreground">Band gap</p>
                    <p className="mt-1 text-lg font-bold">{bandGapLabel}</p>
                  </div>
                  <div className="rounded-lg border p-3">
                    <p className="text-xs font-medium text-muted-foreground">λmax</p>
                    <p className="mt-1 text-lg font-bold">{lambdaMaxLabel}</p>
                  </div>
                  <div className="rounded-lg border p-3">
                    <p className="text-xs font-medium text-muted-foreground">Peaks</p>
                    <p className="mt-1 text-lg font-bold">{peakCount}</p>
                  </div>
                </div>

                <div>
                  <p className="mb-2 text-sm font-medium">
                    Absorbance spectrum{' '}
                    <Badge variant="outline">signal: {result.signal_type}</Badge>
                  </p>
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
                          label={{ value: 'Absorbance', angle: -90, position: 'insideLeft', fontSize: 11 }}
                        />
                        <Tooltip
                          formatter={(value: number) => [value.toFixed(4), 'Absorbance']}
                          labelFormatter={(label: number) => `${label} nm`}
                        />
                        <Line
                          type="monotone"
                          dataKey="absorbance"
                          stroke="#6366f1"
                          dot={false}
                          strokeWidth={2}
                          isAnimationActive={false}
                        />
                        {peaks.map((p, i) => (
                          <ReferenceLine
                            key={i}
                            x={p.x}
                            stroke="#f97316"
                            strokeDasharray="4 4"
                          />
                        ))}
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                <div>
                  <p className="mb-2 text-sm font-medium">Detected peaks</p>
                  {peaks.length === 0 ? (
                    <p className="text-sm text-muted-foreground">No peaks detected.</p>
                  ) : (
                    <div className="overflow-x-auto">
                      <table className="w-full text-sm">
                        <thead className="border-b text-left">
                          <tr>
                            <th className="pb-2 font-medium text-muted-foreground">x (nm)</th>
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
