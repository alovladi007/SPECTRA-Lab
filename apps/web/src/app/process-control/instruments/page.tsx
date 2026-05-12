'use client'

/**
 * Benchtop Instruments — SCPI driver UI
 *
 * Operator surface for the SCPI driver layer landed in PRs #12-#16:
 *
 *   - Lists configured instruments from GET /api/v1/instruments
 *   - Pick one, set the sweep parameters (start_v, stop_v, steps,
 *     settle_delay), POST to /iv-sweep
 *   - Render the resulting I-V trace via recharts (current vs voltage)
 *   - Show sweep metadata (duration, sweep_id) and a link to the
 *     persisted sweep record for retrieval / sharing
 *
 * The actual driver work (and the request) is server-side; this page
 * is the operator-facing UX that turns "API endpoint exists" into
 * "operator clicks button, sees trace, saves it."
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
import { AlertCircle, Play, Zap } from 'lucide-react'
import {
  getErrorMessage,
  processControlAPI,
  type ReadingPayload,
  type SweepResponse,
} from '@/lib/api-client'

interface SweepFormState {
  startV: string
  stopV: string
  steps: string
  settleDelayS: string
}

const DEFAULT_FORM: SweepFormState = {
  startV: '0.0',
  stopV: '5.0',
  steps: '50',
  settleDelayS: '0.0',
}

export default function InstrumentsPage() {
  const [selectedInstrument, setSelectedInstrument] = useState<string | undefined>()
  const [form, setForm] = useState<SweepFormState>(DEFAULT_FORM)
  const [lastSweep, setLastSweep] = useState<SweepResponse | null>(null)

  // ---------------------------------------------------------------------
  // Data — instrument list
  // ---------------------------------------------------------------------
  const instrumentsQuery = useQuery({
    queryKey: ['process-control', 'instruments'],
    queryFn: () => processControlAPI.instruments.list(),
  })

  // Default-select the first instrument once the list lands.
  React.useEffect(() => {
    if (!selectedInstrument && instrumentsQuery.data && instrumentsQuery.data.length > 0) {
      setSelectedInstrument(instrumentsQuery.data[0].id)
    }
  }, [instrumentsQuery.data, selectedInstrument])

  // ---------------------------------------------------------------------
  // Mutation — run sweep
  // ---------------------------------------------------------------------
  const sweepMutation = useMutation({
    mutationFn: async () => {
      if (!selectedInstrument) {
        throw new Error('Select an instrument first')
      }
      const start_v = parseFloat(form.startV)
      const stop_v = parseFloat(form.stopV)
      const steps = parseInt(form.steps, 10)
      const settle_delay_s = parseFloat(form.settleDelayS) || 0
      if (Number.isNaN(start_v) || Number.isNaN(stop_v) || Number.isNaN(steps)) {
        throw new Error('Start, stop, and steps must be numbers')
      }
      if (steps < 2 || steps > 1000) {
        throw new Error('Steps must be between 2 and 1000')
      }
      return processControlAPI.instruments.ivSweep(selectedInstrument, {
        start_v,
        stop_v,
        steps,
        settle_delay_s,
      })
    },
    onSuccess: (data) => setLastSweep(data),
  })

  // ---------------------------------------------------------------------
  // Derived — chart data
  // ---------------------------------------------------------------------
  const chartData = useMemo(() => {
    if (!lastSweep) return []
    return lastSweep.readings.map((r: ReadingPayload) => ({
      voltage: r.voltage,
      current_mA: r.current * 1000, // mA reads better than A on the y-axis
      power_mW: r.power * 1000,
    }))
  }, [lastSweep])

  // ---------------------------------------------------------------------
  // Render
  // ---------------------------------------------------------------------
  return (
    <div className="p-8 space-y-6">
      <div>
        <h1 className="text-3xl font-bold text-gray-900">Benchtop Instruments</h1>
        <p className="mt-2 text-gray-600">
          Run SCPI I-V sweeps on configured SourceMeters. Today supports the Keithley 2400 family.
          Real-hardware vs simulated execution is chosen by{' '}
          <code className="text-xs bg-gray-100 px-1 rounded">SIMULATION_MODE</code> on the backend;
          this UI is the same either way.
        </p>
      </div>

      <div className="grid gap-6 md:grid-cols-3">
        {/* ------------- Configure sweep ------------- */}
        <Card className="md:col-span-1">
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <Zap className="h-5 w-5" /> Configure sweep
            </CardTitle>
            <CardDescription>Pick an instrument and the voltage range to scan.</CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            <div>
              <Label htmlFor="instrument">Instrument</Label>
              <Select
                value={selectedInstrument}
                onValueChange={setSelectedInstrument}
                disabled={instrumentsQuery.isLoading}
              >
                <SelectTrigger>
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {(instrumentsQuery.data ?? []).map((inst) => (
                    <SelectItem key={inst.id} value={inst.id}>
                      {inst.id}{' '}
                      <span className="text-muted-foreground">({inst.kind})</span>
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
                  <code>INSTRUMENT_&lt;ID&gt;_KIND</code> env vars on the
                  process_control service.
                </p>
              )}
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <Label htmlFor="start_v">Start V</Label>
                <Input
                  id="start_v"
                  type="number"
                  step="0.1"
                  value={form.startV}
                  onChange={(e) => setForm({ ...form, startV: e.target.value })}
                />
              </div>
              <div>
                <Label htmlFor="stop_v">Stop V</Label>
                <Input
                  id="stop_v"
                  type="number"
                  step="0.1"
                  value={form.stopV}
                  onChange={(e) => setForm({ ...form, stopV: e.target.value })}
                />
              </div>
              <div>
                <Label htmlFor="steps">Steps</Label>
                <Input
                  id="steps"
                  type="number"
                  min="2"
                  max="1000"
                  value={form.steps}
                  onChange={(e) => setForm({ ...form, steps: e.target.value })}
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
                  value={form.settleDelayS}
                  onChange={(e) => setForm({ ...form, settleDelayS: e.target.value })}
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

        {/* ------------- Trace ------------- */}
        <Card className="md:col-span-2">
          <CardHeader>
            <CardTitle>I-V Trace</CardTitle>
            <CardDescription>
              {lastSweep ? (
                <span>
                  {lastSweep.readings.length} readings · {lastSweep.duration_ms.toFixed(1)} ms ·{' '}
                  {lastSweep.sweep_id ? (
                    <code className="text-xs bg-gray-100 px-1 rounded">{lastSweep.sweep_id}</code>
                  ) : (
                    <span className="text-orange-600">
                      not persisted (DB unavailable)
                    </span>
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
                      if (name === 'current_mA') return [`${value.toFixed(4)} mA`, 'Current']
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
    </div>
  )
}
