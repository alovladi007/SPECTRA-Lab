'use client'

/**
 * Benchtop Instruments — SCPI driver UI
 *
 * Unified operator surface for all three SCPI instrument categories
 * the platform supports:
 *
 *   - SMU (SourceMeter): Keithley 2400 family + Keysight B2900 family
 *     → POST /api/v1/instruments/{id}/iv-sweep  (PRs #12-#16, #23, #24)
 *
 *   - DMM (Digital Multimeter): Agilent 34461A
 *     → POST /api/v1/instruments/{id}/measure   (PR #25)
 *
 *   - AFG (Function Generator): Tektronix AFG31000 family
 *     → POST /api/v1/instruments/{id}/source    (PR #27)
 *
 * The page dispatches the action UI based on the selected instrument's
 * `kind` token from /api/v1/instruments — operators see SMU controls
 * when an SMU is selected, DMM controls when a DMM is, etc. The
 * "wrong" calls (DMM asked to sweep, SMU asked to source) are blocked
 * server-side with a 400 + hint pointing at the right endpoint, but
 * we don't even let the operator try.
 */

import React, { useMemo, useState } from 'react'
import { useMutation, useQuery } from '@tanstack/react-query'
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'

import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Button } from '@/components/ui/button'
import { Badge } from '@/components/ui/badge'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select'
import { AlertCircle, Activity, Play, Zap, Gauge, Waves } from 'lucide-react'

import {
  processControlAPI,
  type InstrumentSummary,
  type ReadingPayload,
  type SweepResponse,
  type MeasurementResponse,
  type MeasureFunction,
  type SourceResponse,
  type Waveform,
  getErrorMessage,
} from '@/lib/api-client'

// ---------------------------------------------------------------------------
// Kind → category dispatch
// ---------------------------------------------------------------------------

type Category = 'smu' | 'dmm' | 'afg' | 'unknown'

function categoryForKind(kind: string): Category {
  if (kind.startsWith('keithley_') || kind.startsWith('keysight_b29')) return 'smu'
  if (kind === 'agilent_34461a') return 'dmm'
  if (kind.startsWith('tektronix_afg310')) return 'afg'
  return 'unknown'
}

function categoryLabel(c: Category): string {
  switch (c) {
    case 'smu':
      return 'SMU (SourceMeter)'
    case 'dmm':
      return 'DMM (Multimeter)'
    case 'afg':
      return 'Function Generator'
    default:
      return 'Unknown'
  }
}

// ---------------------------------------------------------------------------
// Form state
// ---------------------------------------------------------------------------

interface SweepFormState {
  startV: string
  stopV: string
  steps: string
  settleDelayS: string
}

interface MeasureFormState {
  function: MeasureFunction
  rangeValue: string
  fourWire: boolean
}

interface SourceFormState {
  waveform: Waveform
  frequencyHz: string
  amplitude: string
  offsetV: string
  dutyCyclePercent: string
  burstCycles: string
  durationS: string
}

const DEFAULT_SWEEP: SweepFormState = {
  startV: '0.0',
  stopV: '5.0',
  steps: '50',
  settleDelayS: '0.0',
}

const DEFAULT_MEASURE: MeasureFormState = {
  function: 'VOLT:DC',
  rangeValue: '',
  fourWire: false,
}

const DEFAULT_SOURCE: SourceFormState = {
  waveform: 'SIN',
  frequencyHz: '1000',
  amplitude: '1.0',
  offsetV: '0.0',
  dutyCyclePercent: '',
  burstCycles: '',
  durationS: '',
}

// ---------------------------------------------------------------------------
// Page
// ---------------------------------------------------------------------------

export default function InstrumentsPage() {
  const [selectedInstrument, setSelectedInstrument] = useState<string | undefined>()
  const [sweepForm, setSweepForm] = useState<SweepFormState>(DEFAULT_SWEEP)
  const [measureForm, setMeasureForm] = useState<MeasureFormState>(DEFAULT_MEASURE)
  const [sourceForm, setSourceForm] = useState<SourceFormState>(DEFAULT_SOURCE)
  const [lastSweep, setLastSweep] = useState<SweepResponse | null>(null)
  const [lastMeasure, setLastMeasure] = useState<MeasurementResponse | null>(null)
  const [lastSource, setLastSource] = useState<SourceResponse | null>(null)

  // ------------------------------------------------------------------ data
  const instrumentsQuery = useQuery({
    queryKey: ['process-control', 'instruments'],
    queryFn: () => processControlAPI.instruments.list(),
  })

  React.useEffect(() => {
    if (!selectedInstrument && instrumentsQuery.data && instrumentsQuery.data.length > 0) {
      setSelectedInstrument(instrumentsQuery.data[0].id)
    }
  }, [instrumentsQuery.data, selectedInstrument])

  const selected: InstrumentSummary | undefined = useMemo(
    () => instrumentsQuery.data?.find((i) => i.id === selectedInstrument),
    [instrumentsQuery.data, selectedInstrument],
  )
  const category: Category = selected ? categoryForKind(selected.kind) : 'unknown'

  // ------------------------------------------------------------------ mutations
  const sweepMutation = useMutation({
    mutationFn: async () => {
      if (!selectedInstrument) throw new Error('Select an instrument first')
      const start_v = parseFloat(sweepForm.startV)
      const stop_v = parseFloat(sweepForm.stopV)
      const steps = parseInt(sweepForm.steps, 10)
      const settle_delay_s = parseFloat(sweepForm.settleDelayS) || 0
      if (Number.isNaN(start_v) || Number.isNaN(stop_v) || Number.isNaN(steps)) {
        throw new Error('Start, stop, and steps must be numbers')
      }
      if (steps < 2 || steps > 1000) throw new Error('Steps must be between 2 and 1000')
      return processControlAPI.instruments.ivSweep(selectedInstrument, {
        start_v,
        stop_v,
        steps,
        settle_delay_s,
      })
    },
    onSuccess: (data) => setLastSweep(data),
  })

  const measureMutation = useMutation({
    mutationFn: async () => {
      if (!selectedInstrument) throw new Error('Select an instrument first')
      const range = measureForm.rangeValue.trim()
        ? parseFloat(measureForm.rangeValue)
        : null
      return processControlAPI.instruments.measure(selectedInstrument, {
        function: measureForm.function,
        range_value: range,
        four_wire: measureForm.fourWire,
      })
    },
    onSuccess: (data) => setLastMeasure(data),
  })

  const sourceMutation = useMutation({
    mutationFn: async () => {
      if (!selectedInstrument) throw new Error('Select an instrument first')
      const frequency_hz = parseFloat(sourceForm.frequencyHz)
      const amplitude = parseFloat(sourceForm.amplitude)
      const offset_v = parseFloat(sourceForm.offsetV) || 0
      const duty = sourceForm.dutyCyclePercent.trim()
        ? parseFloat(sourceForm.dutyCyclePercent)
        : null
      const burst = sourceForm.burstCycles.trim()
        ? parseInt(sourceForm.burstCycles, 10)
        : null
      const dur = sourceForm.durationS.trim() ? parseFloat(sourceForm.durationS) : null
      if (Number.isNaN(frequency_hz) || frequency_hz <= 0) {
        throw new Error('Frequency must be > 0')
      }
      if (Number.isNaN(amplitude) || amplitude < 0) {
        throw new Error('Amplitude must be ≥ 0')
      }
      return processControlAPI.instruments.source(selectedInstrument, {
        waveform: sourceForm.waveform,
        frequency_hz,
        amplitude,
        offset_v,
        duty_cycle_percent: duty,
        burst_cycles: burst,
        duration_s: dur,
      })
    },
    onSuccess: (data) => setLastSource(data),
  })

  // ------------------------------------------------------------------ chart
  const chartData = useMemo(() => {
    if (!lastSweep) return []
    return lastSweep.readings.map((r: ReadingPayload) => ({
      voltage: r.voltage,
      current_mA: r.current * 1000,
      power_mW: r.power * 1000,
    }))
  }, [lastSweep])

  // ------------------------------------------------------------------ render
  return (
    <div className="p-8 space-y-6">
      <div>
        <h1 className="text-3xl font-bold text-gray-900">Benchtop Instruments</h1>
        <p className="mt-2 text-gray-600">
          Drive configured SCPI instruments — SourceMeter sweeps, DMM
          measurements, function-generator output. Real-hardware vs
          simulated execution is chosen by{' '}
          <code className="text-xs bg-gray-100 px-1 rounded">SIMULATION_MODE</code> on
          the backend; this UI is the same either way.
        </p>
      </div>

      {/* ------------- Instrument picker (always shown) ------------- */}
      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2">
            <Activity className="h-5 w-5" /> Instrument
          </CardTitle>
          <CardDescription>
            Pick a configured instrument. The action panel switches to its category.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <Select
            value={selectedInstrument}
            onValueChange={setSelectedInstrument}
            disabled={instrumentsQuery.isLoading}
          >
            <SelectTrigger className="max-w-md">
              <SelectValue placeholder="Select an instrument…" />
            </SelectTrigger>
            <SelectContent>
              {(instrumentsQuery.data ?? []).map((inst) => (
                <SelectItem key={inst.id} value={inst.id}>
                  {inst.id}
                  <span className="text-muted-foreground"> ({inst.kind})</span>
                  {!inst.has_visa_address && (
                    <Badge variant="outline" className="ml-2 text-xs">
                      sim
                    </Badge>
                  )}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
          {instrumentsQuery.data && instrumentsQuery.data.length === 0 && (
            <p className="mt-2 text-xs text-muted-foreground">
              No instruments configured. Set{' '}
              <code>INSTRUMENT_&lt;ID&gt;_KIND</code> env vars on the process_control
              service.
            </p>
          )}
          {selected && (
            <p className="mt-3 text-sm text-gray-600">
              Selected: <span className="font-medium">{selected.id}</span>{' '}
              ({selected.kind}) · category:{' '}
              <span className="font-medium">{categoryLabel(category)}</span>
            </p>
          )}
        </CardContent>
      </Card>

      {/* ============ SMU branch — IV sweep ============ */}
      {category === 'smu' && (
        <div className="grid gap-6 md:grid-cols-3">
          <Card className="md:col-span-1">
            <CardHeader>
              <CardTitle className="flex items-center gap-2">
                <Zap className="h-5 w-5" /> I-V Sweep
              </CardTitle>
              <CardDescription>
                SourceMeter voltage sweep with per-step measurement.
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="grid grid-cols-2 gap-3">
                <div>
                  <Label htmlFor="start_v">Start V</Label>
                  <Input
                    id="start_v"
                    type="number"
                    step="0.1"
                    value={sweepForm.startV}
                    onChange={(e) => setSweepForm({ ...sweepForm, startV: e.target.value })}
                  />
                </div>
                <div>
                  <Label htmlFor="stop_v">Stop V</Label>
                  <Input
                    id="stop_v"
                    type="number"
                    step="0.1"
                    value={sweepForm.stopV}
                    onChange={(e) => setSweepForm({ ...sweepForm, stopV: e.target.value })}
                  />
                </div>
                <div>
                  <Label htmlFor="steps">Steps</Label>
                  <Input
                    id="steps"
                    type="number"
                    min="2"
                    max="1000"
                    value={sweepForm.steps}
                    onChange={(e) => setSweepForm({ ...sweepForm, steps: e.target.value })}
                  />
                </div>
                <div>
                  <Label htmlFor="settle">Settle (s)</Label>
                  <Input
                    id="settle"
                    type="number"
                    step="0.01"
                    min="0"
                    max="10"
                    value={sweepForm.settleDelayS}
                    onChange={(e) =>
                      setSweepForm({ ...sweepForm, settleDelayS: e.target.value })
                    }
                  />
                </div>
              </div>
              <Button
                onClick={() => sweepMutation.mutate()}
                disabled={!selectedInstrument || sweepMutation.isPending}
                className="w-full"
              >
                <Play className="h-4 w-4 mr-2" />
                {sweepMutation.isPending ? 'Sweeping…' : 'Run sweep'}
              </Button>
              {sweepMutation.isError && (
                <div className="flex items-start gap-2 rounded border border-red-200 bg-red-50 p-3 text-sm text-red-700">
                  <AlertCircle className="h-4 w-4 shrink-0 mt-0.5" />
                  <span>{getErrorMessage(sweepMutation.error)}</span>
                </div>
              )}
            </CardContent>
          </Card>

          <Card className="md:col-span-2">
            <CardHeader>
              <CardTitle>I-V Trace</CardTitle>
              <CardDescription>
                {lastSweep ? (
                  <span>
                    {lastSweep.readings.length} readings ·{' '}
                    {lastSweep.duration_ms.toFixed(1)} ms ·{' '}
                    {lastSweep.sweep_id ? (
                      <code className="text-xs bg-gray-100 px-1 rounded">
                        {lastSweep.sweep_id}
                      </code>
                    ) : (
                      <span className="text-orange-600">not persisted</span>
                    )}
                  </span>
                ) : (
                  'Run a sweep to see the trace here.'
                )}
              </CardDescription>
            </CardHeader>
            <CardContent>
              {chartData.length > 0 ? (
                <ResponsiveContainer width="100%" height={400}>
                  <LineChart data={chartData}>
                    <CartesianGrid strokeDasharray="3 3" />
                    <XAxis
                      dataKey="voltage"
                      type="number"
                      domain={['dataMin', 'dataMax']}
                      label={{ value: 'Voltage (V)', position: 'insideBottom', offset: -5 }}
                    />
                    <YAxis
                      label={{ value: 'Current (mA)', angle: -90, position: 'insideLeft' }}
                    />
                    <Tooltip
                      formatter={(value: number, name: string) => {
                        if (name === 'current_mA')
                          return [`${value.toFixed(4)} mA`, 'Current']
                        if (name === 'power_mW') return [`${value.toFixed(4)} mW`, 'Power']
                        return [value.toFixed(4), name]
                      }}
                      labelFormatter={(v: number) => `V = ${v.toFixed(3)} V`}
                    />
                    <Legend />
                    <Line
                      type="monotone"
                      dataKey="current_mA"
                      stroke="#2563eb"
                      strokeWidth={2}
                      dot={false}
                      name="Current (mA)"
                    />
                  </LineChart>
                </ResponsiveContainer>
              ) : (
                <div className="rounded-md border border-dashed bg-muted/30 p-8 text-center text-sm text-muted-foreground">
                  Run a sweep using the form on the left.
                </div>
              )}
            </CardContent>
          </Card>
        </div>
      )}

      {/* ============ DMM branch — single-shot measurement ============ */}
      {category === 'dmm' && (
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <Gauge className="h-5 w-5" /> Measure
            </CardTitle>
            <CardDescription>
              Single-shot DMM read. Six functions; range optional (auto if blank).
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="grid gap-3 md:grid-cols-3">
              <div>
                <Label htmlFor="meas_fn">Function</Label>
                <Select
                  value={measureForm.function}
                  onValueChange={(v) =>
                    setMeasureForm({ ...measureForm, function: v as MeasureFunction })
                  }
                >
                  <SelectTrigger>
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="VOLT:DC">DC Voltage</SelectItem>
                    <SelectItem value="VOLT:AC">AC Voltage</SelectItem>
                    <SelectItem value="CURR:DC">DC Current</SelectItem>
                    <SelectItem value="CURR:AC">AC Current</SelectItem>
                    <SelectItem value="RES">Resistance</SelectItem>
                    <SelectItem value="FREQ">Frequency</SelectItem>
                  </SelectContent>
                </Select>
              </div>
              <div>
                <Label htmlFor="meas_range">Range (optional)</Label>
                <Input
                  id="meas_range"
                  type="number"
                  step="0.01"
                  placeholder="auto"
                  value={measureForm.rangeValue}
                  onChange={(e) =>
                    setMeasureForm({ ...measureForm, rangeValue: e.target.value })
                  }
                  disabled={measureForm.function === 'FREQ'}
                />
                {measureForm.function === 'FREQ' && (
                  <p className="text-xs text-muted-foreground mt-1">
                    Frequency is auto-ranged only.
                  </p>
                )}
              </div>
              <div className="flex items-end">
                <label className="flex items-center gap-2 text-sm">
                  <input
                    type="checkbox"
                    checked={measureForm.fourWire}
                    onChange={(e) =>
                      setMeasureForm({ ...measureForm, fourWire: e.target.checked })
                    }
                    disabled={measureForm.function !== 'RES'}
                  />
                  4-wire (Kelvin) — only for resistance
                </label>
              </div>
            </div>
            <Button
              onClick={() => measureMutation.mutate()}
              disabled={!selectedInstrument || measureMutation.isPending}
            >
              <Play className="h-4 w-4 mr-2" />
              {measureMutation.isPending ? 'Reading…' : 'Take reading'}
            </Button>
            {measureMutation.isError && (
              <div className="flex items-start gap-2 rounded border border-red-200 bg-red-50 p-3 text-sm text-red-700">
                <AlertCircle className="h-4 w-4 shrink-0 mt-0.5" />
                <span>{getErrorMessage(measureMutation.error)}</span>
              </div>
            )}
            {lastMeasure && (
              <div className="rounded-md border bg-emerald-50 dark:bg-emerald-950/20 p-4">
                <div className="text-3xl font-mono font-bold">
                  {lastMeasure.value.toExponential(6)} {lastMeasure.unit}
                </div>
                <p className="text-xs text-muted-foreground mt-1">
                  {lastMeasure.function} · {lastMeasure.duration_ms.toFixed(1)} ms ·{' '}
                  {new Date(lastMeasure.timestamp).toLocaleTimeString()}
                </p>
              </div>
            )}
          </CardContent>
        </Card>
      )}

      {/* ============ AFG branch — waveform source ============ */}
      {category === 'afg' && (
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <Waves className="h-5 w-5" /> Source
            </CardTitle>
            <CardDescription>
              Function-generator output. Leave duration blank for continuous; set
              ≤10s to auto-stop.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="grid gap-3 md:grid-cols-3">
              <div>
                <Label htmlFor="wave">Waveform</Label>
                <Select
                  value={sourceForm.waveform}
                  onValueChange={(v) =>
                    setSourceForm({ ...sourceForm, waveform: v as Waveform })
                  }
                >
                  <SelectTrigger>
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="SIN">Sine</SelectItem>
                    <SelectItem value="SQU">Square</SelectItem>
                    <SelectItem value="RAMP">Ramp</SelectItem>
                    <SelectItem value="PULS">Pulse</SelectItem>
                    <SelectItem value="DC">DC</SelectItem>
                    <SelectItem value="NOIS">Noise</SelectItem>
                  </SelectContent>
                </Select>
              </div>
              <div>
                <Label htmlFor="freq">Frequency (Hz)</Label>
                <Input
                  id="freq"
                  type="number"
                  step="any"
                  min="0"
                  value={sourceForm.frequencyHz}
                  onChange={(e) =>
                    setSourceForm({ ...sourceForm, frequencyHz: e.target.value })
                  }
                />
              </div>
              <div>
                <Label htmlFor="amp">Amplitude (Vpp)</Label>
                <Input
                  id="amp"
                  type="number"
                  step="0.1"
                  min="0"
                  value={sourceForm.amplitude}
                  onChange={(e) =>
                    setSourceForm({ ...sourceForm, amplitude: e.target.value })
                  }
                />
              </div>
              <div>
                <Label htmlFor="off">Offset (V)</Label>
                <Input
                  id="off"
                  type="number"
                  step="0.1"
                  value={sourceForm.offsetV}
                  onChange={(e) =>
                    setSourceForm({ ...sourceForm, offsetV: e.target.value })
                  }
                />
              </div>
              <div>
                <Label htmlFor="duty">Duty cycle (%, square only)</Label>
                <Input
                  id="duty"
                  type="number"
                  min="0"
                  max="100"
                  step="1"
                  placeholder="50"
                  value={sourceForm.dutyCyclePercent}
                  onChange={(e) =>
                    setSourceForm({ ...sourceForm, dutyCyclePercent: e.target.value })
                  }
                  disabled={sourceForm.waveform !== 'SQU'}
                />
              </div>
              <div>
                <Label htmlFor="burst">Burst cycles (optional)</Label>
                <Input
                  id="burst"
                  type="number"
                  min="1"
                  placeholder="continuous"
                  value={sourceForm.burstCycles}
                  onChange={(e) =>
                    setSourceForm({ ...sourceForm, burstCycles: e.target.value })
                  }
                />
              </div>
              <div className="md:col-span-3">
                <Label htmlFor="dur">Duration (s, ≤10) — blank = leave output ON</Label>
                <Input
                  id="dur"
                  type="number"
                  min="0"
                  max="10"
                  step="0.1"
                  placeholder="0 = continuous"
                  value={sourceForm.durationS}
                  onChange={(e) =>
                    setSourceForm({ ...sourceForm, durationS: e.target.value })
                  }
                />
              </div>
            </div>
            <Button
              onClick={() => sourceMutation.mutate()}
              disabled={!selectedInstrument || sourceMutation.isPending}
            >
              <Play className="h-4 w-4 mr-2" />
              {sourceMutation.isPending ? 'Sourcing…' : 'Apply waveform'}
            </Button>
            {sourceMutation.isError && (
              <div className="flex items-start gap-2 rounded border border-red-200 bg-red-50 p-3 text-sm text-red-700">
                <AlertCircle className="h-4 w-4 shrink-0 mt-0.5" />
                <span>{getErrorMessage(sourceMutation.error)}</span>
              </div>
            )}
            {lastSource && (
              <div className="rounded-md border bg-blue-50 dark:bg-blue-950/20 p-4 space-y-1">
                <p className="text-sm">
                  <span className="font-medium">{lastSource.waveform}</span> at{' '}
                  <span className="font-mono">{lastSource.frequency_hz} Hz</span>,{' '}
                  amplitude{' '}
                  <span className="font-mono">{lastSource.amplitude} Vpp</span>
                </p>
                <p className="text-xs text-muted-foreground">
                  {lastSource.duration_ms.toFixed(0)} ms wall time ·{' '}
                  {lastSource.output_left_on ? (
                    <span className="text-orange-600 font-medium">
                      output left ON
                    </span>
                  ) : (
                    <span className="text-muted-foreground">output stopped</span>
                  )}
                </p>
              </div>
            )}
          </CardContent>
        </Card>
      )}

      {/* ============ Unknown / empty ============ */}
      {category === 'unknown' && selected && (
        <Card>
          <CardContent className="pt-6">
            <p className="text-sm text-muted-foreground">
              Selected instrument has kind{' '}
              <code className="text-xs bg-gray-100 px-1 rounded">{selected.kind}</code>{' '}
              — this platform doesn&apos;t yet ship an action UI for that category.
              The backend route exists; you can call it directly via the API.
            </p>
          </CardContent>
        </Card>
      )}
    </div>
  )
}
