'use client'

import { useState } from 'react'
import { Zap, Loader2, Play, FlaskConical, AlertCircle } from 'lucide-react'
import {
  electricalAPI,
  getErrorMessage,
  type FourPointProbeResult,
} from '@/lib/api-client'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { Badge } from '@/components/ui/badge'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'

// Parse a text field into a finite number, or `null` when blank / non-numeric.
// Used for the optional thickness field (blank => omit from the request) and to
// validate the required voltage / current fields.
function parseNumber(text: string): number | null {
  const trimmed = text.trim()
  if (trimmed === '') return null
  const value = Number(trimmed)
  return Number.isFinite(value) ? value : null
}

export default function FourPointProbePage() {
  const [voltage, setVoltage] = useState('')
  const [current, setCurrent] = useState('')
  const [thickness, setThickness] = useState('')

  const [result, setResult] = useState<FourPointProbeResult | null>(null)
  const [isPending, setIsPending] = useState(false)
  const [error, setError] = useState<unknown>(null)

  const voltageNum = parseNumber(voltage)
  const currentNum = parseNumber(current)
  const thicknessNum = parseNumber(thickness)

  // Required: a finite voltage and current. (The backend 400s on zero current,
  // but we leave that validation to the server so the message stays authoritative.)
  const canAnalyze = voltageNum !== null && currentNum !== null

  const handleAnalyze = async () => {
    setError(null)
    if (voltageNum === null || currentNum === null) {
      setError(new Error('Enter a valid Voltage (V) and Current (A) before analyzing.'))
      return
    }
    setIsPending(true)
    try {
      const res = await electricalAPI.analyzeFourPointProbe({
        voltage_v: voltageNum,
        current_a: currentNum,
        ...(thicknessNum !== null ? { thickness_cm: thicknessNum } : {}),
      })
      setResult(res)
    } catch (e) {
      setResult(null)
      setError(e)
    } finally {
      setIsPending(false)
    }
  }

  // Fill the form with a representative measurement. This is sample INPUT only —
  // every number below the form is computed by the backend.
  const handleLoadSample = () => {
    setVoltage('0.01')
    setCurrent('0.001')
    setThickness('1e-4')
    setError(null)
  }

  const resistivityLabel =
    result == null
      ? '—'
      : result.resistivity_ohm_cm != null
        ? `${result.resistivity_ohm_cm.toExponential(3)} Ω·cm`
        : '— (enter thickness)'

  const conductivityLabel =
    result == null
      ? '—'
      : result.conductivity_s_cm != null
        ? `${result.conductivity_s_cm.toExponential(3)} S/cm`
        : '— (enter thickness)'

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex items-center gap-4">
        <div className="w-12 h-12 bg-gradient-to-br from-yellow-500 to-orange-500 rounded-xl flex items-center justify-center">
          <Zap className="w-6 h-6 text-white" />
        </div>
        <div>
          <h1 className="text-3xl font-bold text-gray-900">Four-Point Probe</h1>
          <p className="text-gray-600 mt-1">
            Sheet resistance from a four-point voltage/current measurement —
            computed by the analysis backend.
          </p>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Input panel */}
        <Card>
          <CardHeader>
            <CardTitle>Measurement Input</CardTitle>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="space-y-2">
              <Label htmlFor="voltage">Voltage V (V)</Label>
              <Input
                id="voltage"
                type="number"
                inputMode="decimal"
                value={voltage}
                onChange={(e) => setVoltage(e.target.value)}
                placeholder="e.g. 0.01"
              />
            </div>

            <div className="space-y-2">
              <Label htmlFor="current">Current I (A)</Label>
              <Input
                id="current"
                type="number"
                inputMode="decimal"
                value={current}
                onChange={(e) => setCurrent(e.target.value)}
                placeholder="e.g. 0.001"
              />
            </div>

            <div className="space-y-2">
              <Label htmlFor="thickness">Thickness (cm, optional)</Label>
              <Input
                id="thickness"
                type="number"
                inputMode="decimal"
                value={thickness}
                onChange={(e) => setThickness(e.target.value)}
                placeholder="e.g. 1e-4 (for resistivity)"
              />
              <p className="text-xs text-muted-foreground">
                Thickness is optional. Provide it to get resistivity and
                conductivity in addition to sheet resistance.
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-3">
              <Button
                onClick={handleAnalyze}
                disabled={isPending || !canAnalyze}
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
              &ldquo;Load sample&rdquo; fills the form with example input values
              (V = 0.01 V, I = 0.001 A, thickness = 1e-4 cm). This is sample INPUT
              data only — every result is computed by the backend.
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
                  Enter a voltage and current (or load the sample) and click
                  Analyze to see backend results.
                </p>
              </div>
            )}

            {isPending && (
              <div className="py-12 text-center text-muted-foreground">
                <Loader2 className="mx-auto mb-4 h-8 w-8 animate-spin" />
                <p className="text-sm">Computing sheet resistance…</p>
              </div>
            )}

            {result && !isPending && (
              <div className="space-y-5">
                <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                  <div className="rounded-lg border p-3">
                    <p className="text-xs font-medium text-muted-foreground">
                      Sheet resistance
                    </p>
                    <p className="mt-1 text-lg font-bold">
                      {result.sheet_resistance_ohm_sq.toFixed(2)} Ω/sq
                    </p>
                  </div>
                  <div className="rounded-lg border p-3">
                    <p className="text-xs font-medium text-muted-foreground">
                      Resistivity
                    </p>
                    <p className="mt-1 text-lg font-bold">{resistivityLabel}</p>
                  </div>
                  <div className="rounded-lg border p-3">
                    <p className="text-xs font-medium text-muted-foreground">
                      Conductivity
                    </p>
                    <p className="mt-1 text-lg font-bold">{conductivityLabel}</p>
                  </div>
                </div>

                <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
                  <Badge variant="outline">method: {result.method}</Badge>
                  <span>
                    geometric factor = {result.geometric_factor.toPrecision(6)}
                  </span>
                </div>
              </div>
            )}
          </CardContent>
        </Card>
      </div>
    </div>
  )
}
