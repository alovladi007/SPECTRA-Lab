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
  ReferenceLine,
} from 'recharts'
import { Sun, Loader2, Play, FlaskConical, AlertCircle, Zap } from 'lucide-react'
import {
  electricalAPI,
  getErrorMessage,
  type SolarCellResult,
} from '@/lib/api-client'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { Badge } from '@/components/ui/badge'
import { Label } from '@/components/ui/label'
import { Input } from '@/components/ui/input'
import { Textarea } from '@/components/ui/textarea'

interface ParsedIV {
  voltage: number[]
  current: number[]
}

// Parse a pasted "voltage, current" table into two parallel numeric arrays.
// Tolerant of comma OR whitespace separators; skips blank / header / non-numeric
// lines so a pasted CSV with a header row still works.
function parseIV(text: string): ParsedIV {
  const voltage: number[] = []
  const current: number[] = []
  for (const rawLine of text.split('\n')) {
    const line = rawLine.trim()
    if (!line || line.startsWith('#')) continue
    const parts = line.split(/[,\s]+/).filter(Boolean)
    if (parts.length < 2) continue
    const v = Number(parts[0])
    const i = Number(parts[1])
    if (!Number.isFinite(v) || !Number.isFinite(i)) continue
    voltage.push(v)
    current.push(i)
  }
  return { voltage, current }
}

// Build a deterministic illuminated single-diode I-V curve to use as convenient
// INPUT. Convention: current is POSITIVE at V=0 (that is Isc) and falls to 0 at
// Voc. Parameters chosen so the backend recovers Voc ~= 0.60 V, Isc = 0.035 A,
// FF ~= 0.77. No Math.random anywhere — this is sample INPUT, not a result.
function buildSampleIV(): string {
  const lines: string[] = []
  const iph = 0.035 // photocurrent (A) -> Isc
  const i0 = 6.68e-9 // diode saturation current (A)
  const nVt = 1.5 * 0.025852 // ideality * thermal voltage (V)
  const steps = 200
  const vMax = 0.65
  for (let k = 0; k <= steps; k++) {
    const v = (vMax * k) / steps
    const i = iph - i0 * (Math.exp(v / nVt) - 1)
    lines.push(`${v.toFixed(5)}, ${i.toFixed(6)}`)
  }
  return lines.join('\n')
}

export default function SolarCellPage() {
  const [input, setInput] = useState('')
  const [cellArea, setCellArea] = useState('') // cm² (optional -> enables efficiency)
  const [irradiance, setIrradiance] = useState('0.1') // W/cm² (AM1.5G one-sun)

  const [result, setResult] = useState<SolarCellResult | null>(null)
  const [curve, setCurve] = useState<ParsedIV | null>(null)
  const [isPending, setIsPending] = useState(false)
  const [error, setError] = useState<unknown>(null)

  const handleAnalyze = async () => {
    setError(null)
    const parsed = parseIV(input)
    if (parsed.voltage.length < 5) {
      setError(
        new Error(
          'Need at least 5 valid "voltage, current" data points. Paste an I-V curve or click "Load sample".',
        ),
      )
      return
    }
    const areaTrimmed = cellArea.trim()
    const areaValue = areaTrimmed === '' ? null : Number(areaTrimmed)
    if (areaValue != null && !Number.isFinite(areaValue)) {
      setError(new Error('Cell area must be a number (cm²), or leave it blank.'))
      return
    }
    const irradianceValue = irradiance.trim() === '' ? 0.1 : Number(irradiance)
    if (!Number.isFinite(irradianceValue)) {
      setError(new Error('Irradiance must be a number (W/cm²).'))
      return
    }

    setIsPending(true)
    try {
      const res = await electricalAPI.analyzeSolarCell({
        voltage: parsed.voltage,
        current: parsed.current,
        // Omit cell_area_cm2 entirely when blank so efficiency stays null.
        ...(areaValue != null ? { cell_area_cm2: areaValue } : {}),
        irradiance_w_cm2: irradianceValue,
      })
      setResult(res)
      setCurve(parsed)
    } catch (e) {
      setResult(null)
      setError(e)
    } finally {
      setIsPending(false)
    }
  }

  const handleLoadSample = () => {
    setInput(buildSampleIV())
    setError(null)
  }

  // Pair the pasted I-V points into chart rows, adding the P-V curve (power =
  // V * I) so the max-power "knee" is visible alongside the I-V trace.
  const chartData = useMemo(() => {
    if (!curve) return []
    return curve.voltage.map((v, i) => {
      const cur = curve.current[i] ?? 0
      return { voltage: v, current: cur, power: v * cur }
    })
  }, [curve])

  const vocLabel = result ? `${result.voc_v.toFixed(3)} V` : '—'
  const iscLabel = result ? `${(result.isc_a * 1000).toFixed(2)} mA` : '—'
  const ffLabel =
    result?.fill_factor_percent != null
      ? `${result.fill_factor_percent.toFixed(1)} %`
      : '—'
  const effLabel =
    result?.efficiency_percent != null
      ? `${result.efficiency_percent.toFixed(2)} %`
      : '— (enter cell area)'

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex items-center gap-4">
        <div className="w-12 h-12 bg-gradient-to-br from-amber-500 to-orange-500 rounded-xl flex items-center justify-center">
          <Sun className="w-6 h-6 text-white" />
        </div>
        <div>
          <h1 className="text-3xl font-bold text-gray-900">Solar Cell I-V Characterization</h1>
          <p className="text-gray-600 mt-1">
            Voc / Isc extraction, fill factor, and power-conversion efficiency from an illuminated
            I-V sweep — computed by the analysis backend.
          </p>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Input panel */}
        <Card>
          <CardHeader>
            <CardTitle>I-V Curve Input</CardTitle>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="space-y-2">
              <Label htmlFor="iv">I-V data (voltage, current per line)</Label>
              <Textarea
                id="iv"
                value={input}
                onChange={(e) => setInput(e.target.value)}
                placeholder={'0.00, 0.035\n0.10, 0.035\n0.20, 0.035\n…'}
                rows={12}
                className="font-mono text-xs"
              />
              <p className="text-xs text-muted-foreground">
                Paste CSV or whitespace-separated values, one point per line. Comma or whitespace
                separators are both accepted; blank and non-numeric lines are ignored. Illuminated
                convention: current is positive at V = 0 (that is Isc) and falls to 0 at Voc.
              </p>
            </div>

            <div className="grid grid-cols-2 gap-4">
              <div className="space-y-2">
                <Label htmlFor="area">Cell area (cm²)</Label>
                <Input
                  id="area"
                  type="number"
                  inputMode="decimal"
                  value={cellArea}
                  onChange={(e) => setCellArea(e.target.value)}
                  placeholder="optional"
                />
                <p className="text-xs text-muted-foreground">Optional — enables efficiency.</p>
              </div>

              <div className="space-y-2">
                <Label htmlFor="irradiance">Irradiance (W/cm²)</Label>
                <Input
                  id="irradiance"
                  type="number"
                  inputMode="decimal"
                  value={irradiance}
                  onChange={(e) => setIrradiance(e.target.value)}
                  placeholder="0.1"
                />
                <p className="text-xs text-muted-foreground">Default 0.1 = AM1.5G one-sun.</p>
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
              &ldquo;Load sample&rdquo; fills in a deterministic illuminated single-diode I-V sweep
              (Voc ≈ 0.60 V, Isc = 0.035 A, FF ≈ 0.77). This is sample INPUT data only — every result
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
                <Sun className="mx-auto mb-4 h-12 w-12 opacity-20" />
                <p className="text-sm">
                  Paste an I-V curve (or load the sample) and click Analyze to see backend results.
                </p>
              </div>
            )}

            {isPending && (
              <div className="py-12 text-center text-muted-foreground">
                <Loader2 className="mx-auto mb-4 h-8 w-8 animate-spin" />
                <p className="text-sm">Analyzing I-V curve…</p>
              </div>
            )}

            {result && !isPending && (
              <div className="space-y-5">
                <div className="grid grid-cols-2 gap-3">
                  <div className="rounded-lg border p-3">
                    <p className="text-xs font-medium text-muted-foreground">Voc (open-circuit)</p>
                    <p className="mt-1 text-lg font-bold">{vocLabel}</p>
                    {result.voc_measured === false && (
                      <p className="mt-1 text-xs text-amber-600">
                        (lower bound — sweep didn&apos;t reach I = 0)
                      </p>
                    )}
                  </div>
                  <div className="rounded-lg border p-3">
                    <p className="text-xs font-medium text-muted-foreground">Isc (short-circuit)</p>
                    <p className="mt-1 text-lg font-bold">{iscLabel}</p>
                  </div>
                  <div className="rounded-lg border p-3">
                    <p className="text-xs font-medium text-muted-foreground">Fill factor</p>
                    <p className="mt-1 text-lg font-bold">{ffLabel}</p>
                  </div>
                  <div className="rounded-lg border p-3">
                    <p className="text-xs font-medium text-muted-foreground">Efficiency (η)</p>
                    <p className="mt-1 text-lg font-bold">{effLabel}</p>
                  </div>
                </div>

                <div className="rounded-lg border border-orange-200 bg-orange-50 p-3">
                  <p className="flex items-center gap-1 text-sm font-semibold text-orange-900">
                    <Zap className="h-4 w-4" />
                    Maximum power point
                  </p>
                  <div className="mt-2 grid grid-cols-3 gap-3 text-sm">
                    <div>
                      <p className="text-xs text-muted-foreground">P_max</p>
                      <p className="font-mono font-semibold">
                        {(result.p_max_w * 1000).toFixed(3)} mW
                      </p>
                    </div>
                    <div>
                      <p className="text-xs text-muted-foreground">V_mp</p>
                      <p className="font-mono font-semibold">{result.v_mp_v.toFixed(3)} V</p>
                    </div>
                    <div>
                      <p className="text-xs text-muted-foreground">I_mp</p>
                      <p className="font-mono font-semibold">
                        {(result.i_mp_a * 1000).toFixed(2)} mA
                      </p>
                    </div>
                  </div>
                </div>

                <div>
                  <p className="mb-2 text-sm font-medium">
                    I-V and P-V characteristics{' '}
                    <Badge variant="outline">
                      irradiance: {result.irradiance_w_cm2} W/cm²
                    </Badge>
                  </p>
                  <div className="h-72 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={chartData} margin={{ top: 5, right: 10, bottom: 20, left: 0 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />
                        <XAxis
                          dataKey="voltage"
                          type="number"
                          domain={['dataMin', 'dataMax']}
                          tick={{ fontSize: 11 }}
                          tickFormatter={(v: number) => v.toFixed(2)}
                          label={{ value: 'Voltage (V)', position: 'insideBottom', offset: -10, fontSize: 11 }}
                        />
                        <YAxis
                          yAxisId="current"
                          tick={{ fontSize: 11 }}
                          label={{ value: 'Current (A)', angle: -90, position: 'insideLeft', fontSize: 11 }}
                        />
                        <YAxis
                          yAxisId="power"
                          orientation="right"
                          tick={{ fontSize: 11 }}
                          label={{ value: 'Power (W)', angle: 90, position: 'insideRight', fontSize: 11 }}
                        />
                        <Tooltip
                          labelFormatter={(label: number) => `${label.toFixed(3)} V`}
                        />
                        <Legend />
                        <ReferenceLine
                          yAxisId="current"
                          x={result.v_mp_v}
                          stroke="#dc2626"
                          strokeDasharray="4 4"
                          label={{ value: 'MPP', position: 'top', fontSize: 11, fill: '#dc2626' }}
                        />
                        <Line
                          yAxisId="current"
                          type="monotone"
                          dataKey="current"
                          name="Current (A)"
                          stroke="#2563eb"
                          dot={false}
                          strokeWidth={2}
                          isAnimationActive={false}
                        />
                        <Line
                          yAxisId="power"
                          type="monotone"
                          dataKey="power"
                          name="Power (W)"
                          stroke="#dc2626"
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
