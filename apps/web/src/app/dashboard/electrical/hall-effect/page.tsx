'use client'

import { useState } from 'react'
import { Zap, Loader2, Play, FlaskConical, AlertCircle } from 'lucide-react'
import {
  electricalAPI,
  getErrorMessage,
  type HallResult,
} from '@/lib/api-client'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { Badge } from '@/components/ui/badge'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'

// Parse a text field into a finite number, or `null` when blank / non-numeric.
function parseNumber(text: string): number | null {
  const trimmed = text.trim()
  if (trimmed === '') return null
  const value = Number(trimmed)
  return Number.isFinite(value) ? value : null
}

export default function HallEffectPage() {
  const [hallVoltage, setHallVoltage] = useState('')
  const [current, setCurrent] = useState('')
  const [magneticField, setMagneticField] = useState('')
  const [thickness, setThickness] = useState('')
  // Optional inputs used by the backend to derive Hall mobility. Provide either
  // one; whichever is filled is sent.
  const [sheetResistance, setSheetResistance] = useState('')
  const [resistivity, setResistivity] = useState('')

  const [result, setResult] = useState<HallResult | null>(null)
  const [isPending, setIsPending] = useState(false)
  const [error, setError] = useState<unknown>(null)

  const hallVoltageNum = parseNumber(hallVoltage)
  const currentNum = parseNumber(current)
  const magneticFieldNum = parseNumber(magneticField)
  const thicknessNum = parseNumber(thickness)
  const sheetResistanceNum = parseNumber(sheetResistance)
  const resistivityNum = parseNumber(resistivity)

  // Required: hall voltage, current, magnetic field, thickness must all be
  // finite numbers. (The backend 400s on zero current / field; we defer those
  // physical-validity checks to the server.)
  const canAnalyze =
    hallVoltageNum !== null &&
    currentNum !== null &&
    magneticFieldNum !== null &&
    thicknessNum !== null

  const handleAnalyze = async () => {
    setError(null)
    if (
      hallVoltageNum === null ||
      currentNum === null ||
      magneticFieldNum === null ||
      thicknessNum === null
    ) {
      setError(
        new Error(
          'Enter valid Hall voltage, Current, Magnetic field, and Thickness before analyzing.',
        ),
      )
      return
    }
    setIsPending(true)
    try {
      const res = await electricalAPI.analyzeHall({
        hall_voltage_v: hallVoltageNum,
        current_a: currentNum,
        magnetic_field_t: magneticFieldNum,
        thickness_cm: thicknessNum,
        ...(sheetResistanceNum !== null
          ? { sheet_resistance_ohm_sq: sheetResistanceNum }
          : {}),
        ...(resistivityNum !== null ? { resistivity_ohm_cm: resistivityNum } : {}),
      })
      setResult(res)
    } catch (e) {
      setResult(null)
      setError(e)
    } finally {
      setIsPending(false)
    }
  }

  // Fill the form with an n-type example. Sample INPUT only — every result is
  // computed by the backend.
  const handleLoadSample = () => {
    setHallVoltage('-0.001')
    setCurrent('0.001')
    setMagneticField('0.5')
    setThickness('1e-4')
    setSheetResistance('45.32')
    setResistivity('')
    setError(null)
  }

  const carrierType = result?.carrier_type ?? ''
  const isNType = carrierType.toLowerCase().includes('n')
  const isPType = carrierType.toLowerCase().includes('p')
  const carrierBadgeClass = isNType
    ? 'bg-green-50 text-green-700 border-green-200'
    : isPType
      ? 'bg-blue-50 text-blue-700 border-blue-200'
      : 'bg-gray-50 text-gray-700 border-gray-200'

  const mobilityLabel =
    result == null
      ? '—'
      : result.hall_mobility_cm2_Vs != null
        ? `${result.hall_mobility_cm2_Vs.toFixed(1)} cm²/(V·s)`
        : '— (provide ρ or R_s)'

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex items-center gap-4">
        <div className="w-12 h-12 bg-gradient-to-br from-yellow-500 to-orange-500 rounded-xl flex items-center justify-center">
          <Zap className="w-6 h-6 text-white" />
        </div>
        <div>
          <h1 className="text-3xl font-bold text-gray-900">Hall Effect</h1>
          <p className="text-gray-600 mt-1">
            Carrier type, concentration, and Hall mobility from a Hall-voltage
            measurement — computed by the analysis backend.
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
              <Label htmlFor="hallVoltage">Hall voltage V_H (V)</Label>
              <Input
                id="hallVoltage"
                type="number"
                inputMode="decimal"
                value={hallVoltage}
                onChange={(e) => setHallVoltage(e.target.value)}
                placeholder="e.g. -0.001"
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
              <Label htmlFor="magneticField">Magnetic field B (T)</Label>
              <Input
                id="magneticField"
                type="number"
                inputMode="decimal"
                value={magneticField}
                onChange={(e) => setMagneticField(e.target.value)}
                placeholder="e.g. 0.5"
              />
            </div>

            <div className="space-y-2">
              <Label htmlFor="thickness">Thickness (cm)</Label>
              <Input
                id="thickness"
                type="number"
                inputMode="decimal"
                value={thickness}
                onChange={(e) => setThickness(e.target.value)}
                placeholder="e.g. 1e-4"
              />
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <div className="space-y-2">
                <Label htmlFor="sheetResistance">Sheet resistance (Ω/sq, optional)</Label>
                <Input
                  id="sheetResistance"
                  type="number"
                  inputMode="decimal"
                  value={sheetResistance}
                  onChange={(e) => setSheetResistance(e.target.value)}
                  placeholder="e.g. 45.32"
                />
              </div>
              <div className="space-y-2">
                <Label htmlFor="resistivity">Resistivity (Ω·cm, optional)</Label>
                <Input
                  id="resistivity"
                  type="number"
                  inputMode="decimal"
                  value={resistivity}
                  onChange={(e) => setResistivity(e.target.value)}
                  placeholder="alternative to R_s"
                />
              </div>
            </div>
            <p className="text-xs text-muted-foreground">
              Provide either sheet resistance or resistivity (not both needed) to
              compute Hall mobility. Whichever is filled is sent.
            </p>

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
              &ldquo;Load sample&rdquo; fills the form with an n-type example
              (V_H = -0.001 V, I = 0.001 A, B = 0.5 T, thickness = 1e-4 cm,
              R_s = 45.32 Ω/sq). This is sample INPUT data only — every result is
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
                <Zap className="mx-auto mb-4 h-12 w-12 opacity-20" />
                <p className="text-sm">
                  Fill in the measurement (or load the sample) and click Analyze
                  to see backend results.
                </p>
              </div>
            )}

            {isPending && (
              <div className="py-12 text-center text-muted-foreground">
                <Loader2 className="mx-auto mb-4 h-8 w-8 animate-spin" />
                <p className="text-sm">Computing Hall parameters…</p>
              </div>
            )}

            {result && !isPending && (
              <div className="space-y-5">
                <div
                  className={`rounded-lg border p-4 ${carrierBadgeClass}`}
                >
                  <p className="text-xs font-medium opacity-80">Carrier type</p>
                  <p className="mt-1 text-2xl font-bold">
                    {result.carrier_type}
                  </p>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  <div className="rounded-lg border p-3">
                    <p className="text-xs font-medium text-muted-foreground">
                      Hall coefficient
                    </p>
                    <p className="mt-1 text-lg font-bold">
                      {result.hall_coefficient_cm3_C.toExponential(3)} cm³/C
                    </p>
                  </div>
                  <div className="rounded-lg border p-3">
                    <p className="text-xs font-medium text-muted-foreground">
                      Carrier concentration
                    </p>
                    <p className="mt-1 text-lg font-bold">
                      {result.carrier_concentration_cm3.toExponential(3)} cm⁻³
                    </p>
                  </div>
                  <div className="rounded-lg border p-3">
                    <p className="text-xs font-medium text-muted-foreground">
                      Sheet carrier density
                    </p>
                    <p className="mt-1 text-lg font-bold">
                      {result.sheet_carrier_density_cm2.toExponential(3)} cm⁻²
                    </p>
                  </div>
                  <div className="rounded-lg border p-3">
                    <p className="text-xs font-medium text-muted-foreground">
                      Hall mobility
                    </p>
                    <p className="mt-1 text-lg font-bold">{mobilityLabel}</p>
                  </div>
                </div>

                {result.resistivity_ohm_cm != null && (
                  <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
                    <Badge variant="outline">
                      ρ = {result.resistivity_ohm_cm.toExponential(3)} Ω·cm
                    </Badge>
                  </div>
                )}
              </div>
            )}
          </CardContent>
        </Card>
      </div>
    </div>
  )
}
