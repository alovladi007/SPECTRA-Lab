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
import { Microscope, Loader2, Play, FlaskConical, AlertCircle } from 'lucide-react'
import { structuralAPI, getErrorMessage, type RoughnessResult } from '@/lib/api-client'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { Badge } from '@/components/ui/badge'
import { Label } from '@/components/ui/label'
import { Textarea } from '@/components/ui/textarea'

// Parse a pasted height profile into a flat numeric array. Each line may hold a
// single height value OR several comma/whitespace-separated values (which are
// flattened into the single list). Blank / header / non-numeric tokens are
// skipped so a pasted CSV with a header row still works.
function parseProfile(text: string): number[] {
  const profile: number[] = []
  for (const rawLine of text.split('\n')) {
    const line = rawLine.trim()
    if (!line || line.startsWith('#')) continue
    for (const token of line.split(/[,\s]+/).filter(Boolean)) {
      const z = Number(token)
      if (Number.isFinite(z)) profile.push(z)
    }
  }
  return profile
}

// Build a deterministic height profile to use as convenient INPUT: a sum of a
// few sine waves so the amplitude roughness (Ra/Rq/…) is nonzero. No Math.random.
// This is sample INPUT data only — every roughness parameter is computed by the
// backend.
function buildSampleProfile(): string {
  const lines: string[] = []
  for (let k = 0; k < 400; k++) {
    const z = Math.sin(k * 0.1) + 0.5 * Math.sin(k * 0.37)
    lines.push(z.toFixed(6))
  }
  return lines.join('\n')
}

export default function MicroscopyPage() {
  const [input, setInput] = useState('')

  const [result, setResult] = useState<RoughnessResult | null>(null)
  const [profile, setProfile] = useState<number[]>([])
  const [isPending, setIsPending] = useState(false)
  const [error, setError] = useState<unknown>(null)

  const handleAnalyze = async () => {
    setError(null)
    const parsed = parseProfile(input)
    if (parsed.length < 5) {
      setError(
        new Error(
          'Need at least 5 valid height values. Paste a profile or click "Load sample".',
        ),
      )
      return
    }
    setIsPending(true)
    try {
      const res = await structuralAPI.analyzeRoughness({ profile: parsed })
      setResult(res)
      setProfile(parsed)
    } catch (e) {
      setResult(null)
      setError(e)
    } finally {
      setIsPending(false)
    }
  }

  const handleLoadSample = () => {
    setInput(buildSampleProfile())
    setError(null)
  }

  // Plot the parsed height profile vs sample index.
  const chartData = useMemo(() => {
    return profile.map((z, i) => ({ sample: i, height: z }))
  }, [profile])

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex items-center gap-4">
        <div className="w-12 h-12 bg-gradient-to-br from-teal-500 to-emerald-500 rounded-xl flex items-center justify-center">
          <Microscope className="w-6 h-6 text-white" />
        </div>
        <div>
          <h1 className="text-3xl font-bold text-gray-900">Surface Roughness</h1>
          <p className="text-gray-600 mt-1">
            ISO-4287 amplitude roughness (Ra/Rq/Rz…) from a 1-D AFM / stylus / microscopy line-scan
            height profile — computed by the analysis backend.
          </p>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Input panel */}
        <Card>
          <CardHeader>
            <CardTitle>Height Profile Input</CardTitle>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="space-y-2">
              <Label htmlFor="profile">Height profile (one height per line)</Label>
              <Textarea
                id="profile"
                value={input}
                onChange={(e) => setInput(e.target.value)}
                placeholder={'0.000000\n0.099833\n0.198669\n…'}
                rows={12}
                className="font-mono text-xs"
              />
              <p className="text-xs text-muted-foreground">
                Paste the height at each sample point, one number per line. Comma or
                whitespace-separated values are also accepted and flattened into a single list;
                blank and non-numeric lines are ignored.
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
              &ldquo;Load sample&rdquo; fills in a synthetic 400-point profile (a sum of two sine
              waves) so the roughness is nonzero. This is sample INPUT data only — every result below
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
                <Microscope className="mx-auto mb-4 h-12 w-12 opacity-20" />
                <p className="text-sm">
                  Paste a height profile (or load the sample) and click Analyze to see backend
                  results.
                </p>
              </div>
            )}

            {isPending && (
              <div className="py-12 text-center text-muted-foreground">
                <Loader2 className="mx-auto mb-4 h-8 w-8 animate-spin" />
                <p className="text-sm">Computing roughness…</p>
              </div>
            )}

            {result && !isPending && (
              <div className="space-y-5">
                <div className="rounded-lg border p-4">
                  <p className="text-xs font-medium text-muted-foreground">
                    Ra (arithmetic mean roughness)
                  </p>
                  <p className="mt-1 text-3xl font-bold">{result.ra.toFixed(4)}</p>
                  <p className="mt-1 text-xs text-muted-foreground">
                    units: same as input (nm / µm / a.u.)
                  </p>
                </div>

                <div className="grid grid-cols-3 gap-3">
                  <div className="rounded-lg border p-3">
                    <p className="text-xs font-medium text-muted-foreground">Rq (RMS)</p>
                    <p className="mt-1 text-lg font-bold">{result.rq.toFixed(4)}</p>
                  </div>
                  <div className="rounded-lg border p-3">
                    <p className="text-xs font-medium text-muted-foreground">Rz (ten-point)</p>
                    <p className="mt-1 text-lg font-bold">{result.rz_ten_point.toFixed(4)}</p>
                  </div>
                  <div className="rounded-lg border p-3">
                    <p className="text-xs font-medium text-muted-foreground">Rt (peak-to-valley)</p>
                    <p className="mt-1 text-lg font-bold">{result.rt_peak_to_valley.toFixed(4)}</p>
                  </div>
                </div>

                <p className="text-xs text-muted-foreground">
                  Skewness (Rsk): {result.skewness_rsk.toFixed(4)} · kurtosis (Rku):{' '}
                  {result.kurtosis_rku.toFixed(4)} · mean height: {result.mean_height.toFixed(4)} ·
                  n = {result.n_points} points. Amplitude units are the same as the input
                  (nm / µm / a.u.).
                </p>

                <div>
                  <p className="mb-2 text-sm font-medium">
                    Height profile{' '}
                    <Badge variant="outline">{result.n_points} points</Badge>
                  </p>
                  <div className="h-64 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={chartData} margin={{ top: 5, right: 10, bottom: 20, left: 0 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
                        <XAxis
                          dataKey="sample"
                          type="number"
                          domain={['dataMin', 'dataMax']}
                          tick={{ fontSize: 11 }}
                          label={{ value: 'Sample', position: 'insideBottom', offset: -10, fontSize: 11 }}
                        />
                        <YAxis
                          tick={{ fontSize: 11 }}
                          label={{ value: 'Height', angle: -90, position: 'insideLeft', fontSize: 11 }}
                        />
                        <Tooltip
                          formatter={(value: number) => [value.toFixed(4), 'Height']}
                          labelFormatter={(label: number) => `sample ${label}`}
                        />
                        <Line
                          type="monotone"
                          dataKey="height"
                          stroke="#14b8a6"
                          dot={false}
                          strokeWidth={2}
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
