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
} from 'recharts'
import { Activity, Loader2, Play, FlaskConical, AlertCircle } from 'lucide-react'
import { electricalAPI, getErrorMessage, type DLTSResult } from '@/lib/api-client'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { Badge } from '@/components/ui/badge'
import { Label } from '@/components/ui/label'
import { Textarea } from '@/components/ui/textarea'
import { Input } from '@/components/ui/input'

// Boltzmann constant in eV/K — used to build the deterministic sample dataset.
const K_B_EV = 8.617333262e-5
// Default Arrhenius prefactor γ for Si electrons (cm⁻²·s⁻¹·K⁻²).
const DEFAULT_GAMMA = 3.25e21

interface ParsedDLTS {
  temperatures_k: number[]
  emission_rates_per_s: number[]
}

// Parse a pasted "temperature_K, emission_rate_per_s" table into two parallel
// numeric arrays. Tolerant of comma OR whitespace separators; skips blank /
// header / non-numeric lines so a pasted CSV with a header row still works.
function parseDLTS(text: string): ParsedDLTS {
  const temperatures_k: number[] = []
  const emission_rates_per_s: number[] = []
  for (const rawLine of text.split('\n')) {
    const line = rawLine.trim()
    if (!line || line.startsWith('#')) continue
    const parts = line.split(/[,\s]+/).filter(Boolean)
    if (parts.length < 2) continue
    const t = Number(parts[0])
    const en = Number(parts[1])
    if (!Number.isFinite(t) || !Number.isFinite(en)) continue
    temperatures_k.push(t)
    emission_rates_per_s.push(en)
  }
  return { temperatures_k, emission_rates_per_s }
}

// Build a deterministic sample DLTS Arrhenius dataset for a known Si trap at
// E_a = 0.42 eV (NO Math.random). For T in 12 steps from 150 to 300 K,
// e_n = γ · σ · T² · exp(-E_a / (k_B · T)) with γ = 3.25e21, σ = 1e-15 cm².
// This is sample INPUT data only — every result below is computed by the backend.
function buildSampleDataset(): string {
  const lines: string[] = []
  const tMin = 150
  const tMax = 300
  const steps = 12
  const Ea = 0.42 // eV
  const sigma = 1e-15 // cm²
  for (let i = 0; i < steps; i++) {
    const T = tMin + ((tMax - tMin) * i) / (steps - 1)
    const en = DEFAULT_GAMMA * sigma * T * T * Math.exp(-Ea / (K_B_EV * T))
    lines.push(`${T.toFixed(1)}, ${en.toExponential(4)}`)
  }
  return lines.join('\n')
}

export default function DLTSPage() {
  const [input, setInput] = useState('')
  const [gamma, setGamma] = useState(String(DEFAULT_GAMMA))

  const [result, setResult] = useState<DLTSResult | null>(null)
  const [parsed, setParsed] = useState<ParsedDLTS | null>(null)
  const [isPending, setIsPending] = useState(false)
  const [error, setError] = useState<unknown>(null)

  const handleAnalyze = async () => {
    setError(null)
    const data = parseDLTS(input)
    if (data.temperatures_k.length < 3) {
      setError(
        new Error(
          'Need at least 3 valid "temperature_K, emission_rate_per_s" data points. Paste a dataset or click "Load sample".',
        ),
      )
      return
    }
    const gammaValue = Number(gamma)
    setIsPending(true)
    try {
      const res = await electricalAPI.analyzeDlts({
        temperatures_k: data.temperatures_k,
        emission_rates_per_s: data.emission_rates_per_s,
        gamma_cm2_s_k2: Number.isFinite(gammaValue) ? gammaValue : undefined,
      })
      setResult(res)
      setParsed(data)
    } catch (e) {
      setResult(null)
      setError(e)
    } finally {
      setIsPending(false)
    }
  }

  const handleLoadSample = () => {
    setInput(buildSampleDataset())
    setError(null)
  }

  // Build the Arrhenius plot points from the analyzed input arrays:
  // x = 1000 / T (K⁻¹), y = ln(e_n / T²). Only positive T and e_n yield a
  // finite y, so guard against the backend's non-positive rejection cases.
  const chartData = useMemo(() => {
    if (!parsed) return []
    const points: { invT: number; lnRate: number }[] = []
    for (let i = 0; i < parsed.temperatures_k.length; i++) {
      const T = parsed.temperatures_k[i]
      const en = parsed.emission_rates_per_s[i]
      if (T <= 0 || en <= 0) continue
      points.push({ invT: 1000 / T, lnRate: Math.log(en / (T * T)) })
    }
    // Sort by 1000/T so the connecting line traces the linear trend cleanly.
    return points.sort((a, b) => a.invT - b.invT)
  }, [parsed])

  const poorFit = result != null && result.r_squared < 0.98

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex items-center gap-4">
        <div className="w-12 h-12 bg-gradient-to-br from-amber-500 to-orange-500 rounded-xl flex items-center justify-center">
          <Activity className="w-6 h-6 text-white" />
        </div>
        <div>
          <h1 className="text-3xl font-bold text-gray-900">
            DLTS — Deep-Level Transient Spectroscopy
          </h1>
          <p className="text-gray-600 mt-1">
            Arrhenius fit of ln(e_n / T²) vs 1/T to extract the trap activation energy and capture
            cross-section — computed by the analysis backend.
          </p>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Input panel */}
        <Card>
          <CardHeader>
            <CardTitle>Arrhenius Data Input</CardTitle>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="space-y-2">
              <Label htmlFor="dlts-data">
                DLTS Arrhenius data (temperature_K, emission_rate_per_s per line)
              </Label>
              <Textarea
                id="dlts-data"
                value={input}
                onChange={(e) => setInput(e.target.value)}
                placeholder={'150.0, 1.2e3\n163.6, 4.8e3\n177.3, 1.7e4\n…'}
                rows={12}
                className="font-mono text-xs"
              />
              <p className="text-xs text-muted-foreground">
                Paste CSV or whitespace-separated values, one (T, e_n) point per line. Comma or
                whitespace separators are both accepted; blank and non-numeric lines are ignored.
              </p>
            </div>

            <div className="space-y-2">
              <Label htmlFor="gamma">Arrhenius prefactor γ (cm⁻²·s⁻¹·K⁻²)</Label>
              <Input
                id="gamma"
                type="number"
                value={gamma}
                onChange={(e) => setGamma(e.target.value)}
                placeholder={String(DEFAULT_GAMMA)}
                className="font-mono text-xs"
              />
              <p className="text-xs text-muted-foreground">
                γ is material- and carrier-dependent (default {DEFAULT_GAMMA.toExponential(2)} for Si
                electrons). It only scales the extracted capture cross-section — the trap activation
                energy E_a is unaffected.
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-3">
              <Button
                onClick={handleAnalyze}
                disabled={isPending}
                className="flex items-center gap-2"
              >
                {isPending ? (
                  <Loader2 className="w-4 h-4 animate-spin" />
                ) : (
                  <Play className="w-4 h-4" />
                )}
                Analyze
              </Button>
              <Button
                variant="outline"
                onClick={handleLoadSample}
                className="flex items-center gap-2"
              >
                <FlaskConical className="w-4 h-4" />
                Load sample
              </Button>
            </div>
            <p className="text-xs text-muted-foreground">
              &ldquo;Load sample&rdquo; fills in a deterministic example for a known Si trap at E_a =
              0.42 eV (12 points from 150–300 K). This is sample INPUT data only — every result below
              is computed by the backend.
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
                  Paste a DLTS dataset (or load the sample) and click Analyze to see backend results.
                </p>
              </div>
            )}

            {isPending && (
              <div className="py-12 text-center text-muted-foreground">
                <Loader2 className="mx-auto mb-4 h-8 w-8 animate-spin" />
                <p className="text-sm">Fitting Arrhenius relation…</p>
              </div>
            )}

            {result && !isPending && (
              <div className="space-y-5">
                {/* Hero number: trap activation energy */}
                <div className="rounded-lg border bg-amber-50/50 p-4">
                  <p className="text-xs font-medium text-muted-foreground">
                    Trap activation energy E_a
                  </p>
                  <p className="mt-1 text-4xl font-bold text-amber-700">
                    {result.trap_energy_ev.toFixed(3)} eV
                  </p>
                </div>

                <div className="grid grid-cols-2 gap-3">
                  <div className="rounded-lg border p-3">
                    <p className="text-xs font-medium text-muted-foreground">
                      Capture cross-section σ
                    </p>
                    <p className="mt-1 text-lg font-bold">
                      {result.capture_cross_section_cm2.toExponential(2)} cm²
                    </p>
                  </div>
                  <div className="rounded-lg border p-3">
                    <p className="text-xs font-medium text-muted-foreground">Fit quality R²</p>
                    <p className="mt-1 text-lg font-bold">{result.r_squared.toFixed(4)}</p>
                  </div>
                </div>

                <p className="text-xs text-muted-foreground">
                  Fit over {result.n_points} points · γ = {result.gamma_cm2_s_k2.toExponential(2)}{' '}
                  cm⁻²·s⁻¹·K⁻² · slope {result.arrhenius_slope.toExponential(3)} · intercept{' '}
                  {result.arrhenius_intercept.toFixed(3)}
                </p>

                {poorFit && (
                  <div className="flex items-start gap-2 rounded-lg border border-amber-200 bg-amber-50 p-3 text-sm text-amber-800">
                    <AlertCircle className="mt-0.5 h-4 w-4 flex-shrink-0" />
                    <span>
                      The Arrhenius fit is poor (R² &lt; 0.98). The extracted E_a and σ may be
                      unreliable — check for noise, a non-linear trend, or a mixed trap signature.
                    </span>
                  </div>
                )}

                <div>
                  <p className="mb-2 text-sm font-medium">
                    Arrhenius plot{' '}
                    <Badge variant="outline">ln(e_n / T²) vs 1000/T</Badge>
                  </p>
                  <div className="h-64 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart
                        data={chartData}
                        margin={{ top: 5, right: 10, bottom: 20, left: 10 }}
                      >
                        <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
                        <XAxis
                          dataKey="invT"
                          type="number"
                          domain={['dataMin', 'dataMax']}
                          tick={{ fontSize: 11 }}
                          tickFormatter={(v: number) => v.toFixed(2)}
                          label={{
                            value: '1000/T (K⁻¹)',
                            position: 'insideBottom',
                            offset: -10,
                            fontSize: 11,
                          }}
                        />
                        <YAxis
                          tick={{ fontSize: 11 }}
                          domain={['auto', 'auto']}
                          tickFormatter={(v: number) => v.toFixed(1)}
                          label={{
                            value: 'ln(e_n / T²)',
                            angle: -90,
                            position: 'insideLeft',
                            fontSize: 11,
                          }}
                        />
                        <Tooltip
                          formatter={(value: number) => [value.toFixed(3), 'ln(e_n / T²)']}
                          labelFormatter={(label: number) => `1000/T = ${label.toFixed(3)} K⁻¹`}
                        />
                        <Line
                          type="linear"
                          dataKey="lnRate"
                          stroke="#f97316"
                          strokeWidth={2}
                          dot={{ r: 3, fill: '#f97316' }}
                          isAnimationActive={false}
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
