/**
 * CVD Manufacturing Execution System
 * Chemical Vapor Deposition process control and monitoring
 */

"use client"

import React, { useState, useEffect, useRef, useCallback } from 'react'
import Link from 'next/link'
import { recheckSelection, useLaunchSession } from '@/components/cvd/RunConfigurationWizard'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from '@/components/ui/card'
import { Badge } from '@/components/ui/badge'
import { Separator } from '@/components/ui/separator'
import { Button } from '@/components/ui/button'
import { MesFormDialog } from '@/components/manufacturing/mes-crud'
import { useAuthStore } from '@/stores'
import { getAccessToken } from '@/lib/api-client'
import { Flame, Beaker, PlayCircle, BarChart3, Settings, RefreshCw, CheckCircle, Clock, AlertCircle } from 'lucide-react'
import { RoleDisplay } from '@/components/shared/RBACActionButtons'
import {
  cvdApi,
  type CVDProcessMode,
  type CVDRecipe,
  type CVDRun,
  type CVDDashboard
} from '@/lib/api/cvd'


function rangeText(range: unknown, unit: string) {
  if (!range || typeof range !== 'object' || (Array.isArray(range) && range.length !== 2)) return '—'
  const { min, max } = Array.isArray(range)
    ? { min: range[0], max: range[1] }
    : range as { min?: unknown; max?: unknown }
  return typeof min === 'number' && Number.isFinite(min) &&
    typeof max === 'number' && Number.isFinite(max) && min <= max
    ? min + '–' + max + ' ' + unit : '—'
}

function materials(mode: CVDProcessMode): string[] {
  const list = mode.capabilities?.materials
  return Array.isArray(list) ? list.filter((v): v is string => typeof v === 'string') : []
}

export const CVDMES: React.FC = () => {
  const user = useAuthStore(s => s.user)
  const signedIn = useAuthStore(s => s.isAuthenticated)
  const loading = useAuthStore(s => s.loading)
  if (loading) return <p role="status">Checking access…</p>
  if (!signedIn || !user?.organization_id) return <Link href="/login">Sign in to view CVD records</Link>
  return <Records key={[user.organization_id, user.id, user.role].join('/')}
    organizationId={user.organization_id}
    canEdit={['admin', 'engineer', 'pi'].includes(user.role)} />
}

function Records({ organizationId, canEdit }: { organizationId: string; canEdit: boolean }) {
  const current = useLaunchSession(organizationId)
  const launchPending = useRef(false)
  const [registryError, setRegistryError] = useState(false)
  const [processModes, setProcessModes] = useState<CVDProcessMode[]>([])
  const [recipes, setRecipes] = useState<CVDRecipe[]>([])
  const [runs, setRuns] = useState<CVDRun[]>([])
  const [dashboard, setDashboard] = useState<CVDDashboard | null>(null)
  const [loadFailed, setLoadFailed] = useState(false)
  const [loading, setLoading] = useState(true)

  const loadTicket = useRef<symbol | null>(null)

  // Phase 6.4: instruments feed the New Run dialog; runRecipe tracks which
  // recipe the dialog was opened for.
  const [instruments, setInstruments] = useState<Array<{ id: string; name: string }>>([])
  const [runRecipe, setRunRecipe] = useState<CVDRecipe | null>(null)
  const [exporting, setExporting] = useState<string | null>(null)

  // Download a run export (csv | pdf) as a real file via authed fetch.
  const exportRun = async (runId: string, format: 'csv' | 'pdf') => {
    setExporting(`${runId}:${format}`)
    try {
      const res = await fetch(`/api/v1/cvd/runs/${runId}/export?format=${format}`, {
        headers: { Authorization: `Bearer ${getAccessToken()}` },
      })
      if (!res.ok) {
        const detail = await res.json().then(d => d?.detail).catch(() => null)
        throw new Error(detail ? String(detail) : `Export failed (${res.status})`)
      }
      const blob = await res.blob()
      const url = URL.createObjectURL(blob)
      const a = document.createElement('a')
      a.href = url
      a.download =
        res.headers.get('content-disposition')?.match(/filename="?([^";]+)"?/)?.[1] ??
        `cvd_run_${runId}.${format}`
      a.click()
      URL.revokeObjectURL(url)
    } catch (err) {
      console.error('Export failed:', err)
      alert(err instanceof Error ? err.message : 'Export failed')
    } finally {
      setExporting(null)
    }
  }

  const loadData = useCallback(async () => {
    const request = Symbol()
    loadTicket.current = request
    setLoading(true)
    try {
      // Org comes from the auth token server-side; no client-supplied org id.
      const [modesData, recipesData, runsData, tools] = await Promise.all([
        cvdApi.getProcessModes({}),
        cvdApi.getRecipes({ limit: 50 }),
        cvdApi.getRuns({ limit: 50 }),
        cvdApi.getInstruments().catch(() => undefined),
      ])
      if (request !== loadTicket.current) return
      if ([...modesData, ...recipesData, ...runsData].some(r => r.org_id !== organizationId)) {
        throw new Error('Unexpected record scope')
      }
      setProcessModes(modesData)
      setRecipes(recipesData)
      setRuns(runsData)
      const count = (status: string) => runsData.filter(r => r.status.toLowerCase() === status).length
      const succeeded = count('succeeded')
      const finished = succeeded + count('failed') + count('aborted')
      setDashboard({
        process_modes: modesData.length,
        total_recipes: recipesData.length,
        total_runs: runsData.length,
        draft_recipes: recipesData.filter(r => r.status === 'draft').length,
        approved_recipes: recipesData.filter(r => r.status === 'approved').length,
        queued_runs: count('queued'), running_runs: count('running'),
        completed_runs: succeeded, failed_runs: count('failed'),
        completion_rate: finished ? 100 * succeeded / finished : null,
      })
      setLoadFailed(false)
      setRegistryError(!tools)
      setInstruments((tools ?? []).filter(t => t.status === 'online'))
    } catch {
      if (request !== loadTicket.current) return
      setLoadFailed(true)
      setDashboard(null)
      setProcessModes([])
      setRecipes([])
      setRuns([])
      setInstruments([])
    } finally {
      if (request === loadTicket.current) setLoading(false)
    }
  }, [organizationId])

  useEffect(() => {
    void loadData()
    return () => { loadTicket.current = null }
  }, [loadData])

  const recipeMode = processModes.find(m => m.id === runRecipe?.process_mode_id) ?? runRecipe?.process_mode

  const getStatusColor = (status: string) => {
    switch (status?.toLowerCase()) {
      case 'succeeded': return 'default'
      case 'running': return 'secondary'
      case 'failed': return 'destructive'
      case 'aborted': return 'outline'
      case 'queued': return 'outline'
      default: return 'outline'
    }
  }

  const getStatusIcon = (status: string) => {
    switch (status?.toLowerCase()) {
      case 'succeeded': return <CheckCircle className="w-4 h-4 text-green-500" />
      case 'running': return <Clock className="w-4 h-4 text-blue-500 animate-pulse" />
      case 'failed': return <AlertCircle className="w-4 h-4 text-red-500" />
      case 'aborted': return <AlertCircle className="w-4 h-4 text-gray-500" />
      case 'queued': return <Clock className="w-4 h-4 text-gray-400" />
      default: return null
    }
  }

  const formatPressureMode = (mode: string) => {
    const modes: Record<string, string> = {
      'LPCVD': 'Low Pressure',
      'APCVD': 'Atmospheric Pressure',
      'PECVD': 'Plasma Enhanced',
      'UHVCVD': 'Ultra-High Vacuum',
      'MOCVD': 'Metal-Organic'
    }
    return modes[mode] || mode
  }

  const formatEnergyMode = (mode: string) => {
    const modes: Record<string, string> = {
      'THERMAL': 'Thermal',
      'PLASMA': 'Plasma',
      'PHOTO': 'Photo-Assisted',
      'LASER': 'Laser-Assisted'
    }
    return modes[mode.toUpperCase()] || mode
  }

  return (
    <div className="p-4 sm:p-6 space-y-6 bg-slate-50 text-slate-900 [--muted-foreground:71,85,105]">
      {/* Header */}
      <div className="flex flex-wrap gap-3 justify-between items-start">
        <div>
          <h1 className="text-3xl font-bold">CVD Manufacturing</h1>
          <p className="text-muted-foreground mt-1">
            Chemical Vapor Deposition process control and monitoring
          </p>
        </div>
        <div className="flex flex-col items-end gap-2">
          <div className="flex items-center gap-2">
            <RoleDisplay showPermissions={false} />
            <Button onClick={loadData} variant="outline" size="sm" disabled={loading}>
              <RefreshCw className={`w-4 h-4 mr-2 ${loading ? 'animate-spin' : ''}`} />
              Refresh
            </Button>
          </div>
          {dashboard && (
            <div className="flex gap-2">
              <Badge variant="outline" className="text-xs">{dashboard.total_recipes} Recipes</Badge>
              <Badge variant="outline" className="text-xs">{dashboard.total_runs} Recent Runs</Badge>
            </div>
          )}
        </div>
      </div>

      <Separator />

      {/* Dashboard Cards */}
      {loading ? (
        <div className="text-center py-12 text-muted-foreground">Loading CVD data...</div>
      ) : !dashboard ? (
        <div className="text-center py-12 text-muted-foreground">
          CVD data unavailable. Refresh to retry.
        </div>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
          <Card>
            <CardHeader className="pb-3">
              <CardTitle className="text-sm font-medium flex items-center gap-2">
                <Settings className="w-4 h-4 text-blue-500" />
                Process Modes
              </CardTitle>
            </CardHeader>
            <CardContent>
              <div className="text-2xl font-bold">{dashboard.process_modes}</div>
              <p className="text-xs text-muted-foreground">Loaded configurations</p>
            </CardContent>
          </Card>

          <Card>
            <CardHeader className="pb-3">
              <CardTitle className="text-sm font-medium flex items-center gap-2">
                <Beaker className="w-4 h-4 text-purple-500" />
                Recipes
              </CardTitle>
            </CardHeader>
            <CardContent>
              <div className="text-2xl font-bold">{dashboard.total_recipes}</div>
              <p className="text-xs text-muted-foreground">{dashboard.approved_recipes} approved, {dashboard.draft_recipes} draft</p>
            </CardContent>
          </Card>

          <Card>
            <CardHeader className="pb-3">
              <CardTitle className="text-sm font-medium flex items-center gap-2">
                <PlayCircle className="w-4 h-4 text-green-500" />
                Running
              </CardTitle>
            </CardHeader>
            <CardContent>
              <div className="text-2xl font-bold text-green-600">{dashboard.running_runs}</div>
              <p className="text-xs text-muted-foreground">{dashboard.queued_runs} queued</p>
            </CardContent>
          </Card>

          <Card>
            <CardHeader className="pb-3">
              <CardTitle className="text-sm font-medium flex items-center gap-2">
                <BarChart3 className="w-4 h-4 text-orange-500" />
                Success Rate
              </CardTitle>
            </CardHeader>
            <CardContent>
              <div className="text-2xl font-bold">{dashboard.completion_rate == null ? "—" : dashboard.completion_rate.toFixed(1) + "%"}</div>
              <p className="text-xs text-muted-foreground">Among succeeded, failed and aborted runs in the latest 50</p>
            </CardContent>
          </Card>
        </div>
      )}

      {!loadFailed && !loading && <p className="text-sm text-muted-foreground">
        Showing up to 50 recent runs, 50 recipes and 100 modes.{" "}
        <Link className="underline" href="/cvd/workspace">Open CVD workspace and measurements</Link>
      </p>}
      {!loading && !loadFailed && canEdit && registryError && (
        <p role="alert">Instrument registry unavailable. Refresh to retry.</p>
      )}
      {!loading && !loadFailed && canEdit && !registryError && !instruments.length && (
        <p>No online instrument is registered for this organization.</p>
      )}
      {!loadFailed && !loading && (
      <Tabs defaultValue="recipes" className="space-y-6">
        <TabsList className="grid h-auto w-full grid-cols-2 sm:grid-cols-3 lg:grid-cols-5">
          <TabsTrigger value="recipes">
            <Beaker className="w-4 h-4 mr-2" />
            Recipes
          </TabsTrigger>
          <TabsTrigger value="runs">
            <PlayCircle className="w-4 h-4 mr-2" />
            Runs
          </TabsTrigger>
          <TabsTrigger value="modes">
            <Settings className="w-4 h-4 mr-2" />
            Process Modes
          </TabsTrigger>
          <TabsTrigger value="monitor">
            <Flame className="w-4 h-4 mr-2" />
            Run snapshot
          </TabsTrigger>
          <TabsTrigger value="results">
            <BarChart3 className="w-4 h-4 mr-2" />
            Results
          </TabsTrigger>
        </TabsList>

        {/* Recipes Tab */}
        <TabsContent value="recipes" className="space-y-4">
          <Card>
            <CardHeader>
              <CardTitle>CVD Recipes</CardTitle>
              <CardDescription>Process recipes with temperature, gas flows, and plasma settings</CardDescription>
            </CardHeader>
            <CardContent>
              {recipes.length === 0 ? (
                <div className="text-center py-12 text-muted-foreground">
                  No CVD recipes found. Create a recipe to start processing.
                </div>
              ) : (
                <div className="space-y-3">
                  {recipes.map((recipe) => (
                    <div key={recipe.id} className="flex flex-wrap gap-3 items-center justify-between p-4 border rounded-lg hover:bg-accent [overflow-wrap:anywhere]">
                      <div className="flex items-center gap-3 flex-1 min-w-48">
                        <Beaker className="w-5 h-5 text-purple-500" />
                        <div>
                          <div className="flex items-center gap-2">
                            <h4 className="font-medium">{recipe.name}</h4>
                            <Badge variant="outline" className="text-xs">{recipe.status}</Badge>
                          </div>
                          <p className="text-sm text-muted-foreground">
                            {recipe.film_target} · {recipe.thickness_target_nm} nm
                          </p>
                        </div>
                      </div>
                      <div className="flex flex-wrap items-center gap-4">
                        <div className="text-right text-sm">
                          <p className="font-medium">{recipe.recipe_steps?.length || 0} steps</p>
                          <p className="text-xs text-muted-foreground">Multi-step process</p>
                        </div>
                        <Button
                          size="sm"
                          variant="outline"
                          disabled={!canEdit || recipe.status !== 'approved' || !instruments.length}
                          onClick={() => setRunRecipe(recipe)}
                          data-testid={`cvd-run-recipe-${recipe.id}`}
                        >
                          <PlayCircle className="w-4 h-4 mr-1" />
                          Run
                        </Button>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </CardContent>
          </Card>
        </TabsContent>

        {/* Runs Tab */}
        <TabsContent value="runs" className="space-y-4">
          <Card>
            <CardHeader>
              <CardTitle>CVD Process Runs</CardTitle>
              <CardDescription>Active and historical CVD process executions</CardDescription>
            </CardHeader>
            <CardContent>
              {runs.length === 0 ? (
                <div className="text-center py-12 text-muted-foreground">
                  No CVD runs found. Execute a recipe to start processing wafers.
                </div>
              ) : (
                <div className="space-y-3">
                  {runs.map((run) => (
                    <div key={run.id} className="flex flex-wrap gap-3 items-center justify-between p-4 border rounded-lg hover:bg-accent [overflow-wrap:anywhere]">
                      <div className="flex items-center gap-3 flex-1 min-w-48">
                        {getStatusIcon(run.status)}
                        <div>
                          <h4 className="font-medium">
                            {run.recipe?.name || `Run ${run.id.substring(0, 8)}`}
                          </h4>
                          <p className="text-sm text-muted-foreground">
                            {run.wafer_ids?.length ?? "—"} wafers
                            {run.actual_temperature_c != null && ` • ${run.actual_temperature_c}°C`}
                            {run.actual_pressure_pa != null && ` • ${(run.actual_pressure_pa / 133.322).toFixed(2)} Torr`}
                          </p>
                        </div>
                      </div>
                      <div className="flex flex-wrap items-center gap-4">
                        <Link href={'/cvd/runs/' + run.id} className="underline text-sm">Run details</Link>
                        {run.start_time && (
                          <div className="text-right text-sm">
                            <p className="text-xs text-muted-foreground">Started</p>
                            <p className="font-medium">{new Date(run.start_time).toLocaleString()}</p>
                          </div>
                        )}
                        <Badge variant={getStatusColor(run.status)}>
                          {run.status?.toUpperCase() || 'UNKNOWN'}
                        </Badge>
                        <div className="flex gap-1">
                          <Button
                            size="sm"
                            variant="outline"
                            disabled={exporting === `${run.id}:csv`}
                            onClick={() => exportRun(run.id, 'csv')}
                            title="Download telemetry CSV"
                          >
                            {exporting === `${run.id}:csv` ? '…' : 'CSV'}
                          </Button>
                          <Button
                            size="sm"
                            variant="outline"
                            disabled={exporting === `${run.id}:pdf`}
                            onClick={() => exportRun(run.id, 'pdf')}
                            title="Download run report PDF"
                          >
                            {exporting === `${run.id}:pdf` ? '…' : 'PDF'}
                          </Button>
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </CardContent>
          </Card>
        </TabsContent>

        {/* Process Modes Tab */}
        <TabsContent value="modes" className="space-y-4">
          <Card>
            <CardHeader>
              <CardTitle>CVD Process Modes</CardTitle>
              <CardDescription>Available CVD configurations and reactor settings</CardDescription>
            </CardHeader>
            <CardContent>
              {processModes.length === 0 ? (
                <div className="text-center py-12 text-muted-foreground">
                  No process modes configured.
                </div>
              ) : (
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                  {processModes.map((mode) => (
                    <div key={mode.id} className="p-4 border rounded-lg space-y-3">
                      <div className="flex items-center justify-between">
                        <div className="flex items-center gap-2">
                          <Settings className="w-5 h-5 text-blue-500" />
                          <h4 className="font-medium">{mode.pressure_mode}</h4>
                        </div>
                        <Badge variant="outline">{mode.name}</Badge>
                      </div>
                      <div className="grid grid-cols-2 gap-2 text-sm">
                        <div>
                          <span className="text-muted-foreground">Pressure:</span>
                          <p className="font-medium">{formatPressureMode(mode.pressure_mode)}</p>
                        </div>
                        <div>
                          <span className="text-muted-foreground">Energy:</span>
                          <p className="font-medium">{formatEnergyMode(mode.energy_mode)}</p>
                        </div>
                        <div>
                          <span className="text-muted-foreground">Reactor:</span>
                          <p className="font-medium">{mode.reactor_type}</p>
                        </div>
                        <div>
                          <span className="text-muted-foreground">Chemistry:</span>
                          <p className="font-medium">{mode.chemistry_type}</p>
                        </div>
                      </div>
                      {materials(mode).length > 0 && (
                        <div>
                          <span className="text-xs text-muted-foreground">Materials:</span>
                          <div className="flex flex-wrap gap-1 mt-1">
                            {materials(mode).map((material, idx) => (
                              <Badge key={idx} variant="outline" className="text-xs">
                                {material}
                              </Badge>
                            ))}
                          </div>
                        </div>
                      )}
                      <div className="text-xs text-muted-foreground">
                        Temperature {rangeText(mode.capabilities?.temperature_range_c, '°C')}
                        {' • '}
                        Pressure {rangeText(mode.capabilities?.pressure_range_pa, 'Pa')}
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </CardContent>
          </Card>
        </TabsContent>

        {/* Run snapshot Tab */}
        <TabsContent value="monitor">
          <Card>
            <CardHeader>
              <CardTitle>Running processes</CardTitle>
              <CardDescription>Snapshot of the latest 50 records. Refresh to check for changes or open a run for recorded telemetry.</CardDescription>
            </CardHeader>
            <CardContent>
              <div className="space-y-4">
                {runs.filter(r => r.status?.toLowerCase() === 'running').length === 0 ? (
                  <div className="text-center py-12 text-muted-foreground">
                    No running processes among the loaded records.
                  </div>
                ) : (
                  runs.filter(r => r.status?.toLowerCase() === 'running').map((run) => (
                    <div key={run.id} className="p-4 border rounded-lg space-y-3">
                      <div className="flex items-center justify-between">
                        <h4 className="font-medium flex items-center gap-2">
                          <Clock className="w-4 h-4 text-blue-500 animate-pulse" />
                          {run.recipe?.name || `Run ${run.id.substring(0, 8)}`}
                        </h4>
                        <Badge variant="secondary">RUNNING</Badge>
                      </div>
                      <Link href={'/cvd/runs/' + run.id} className="inline-block underline text-sm">View run and telemetry</Link>
                      <div className="grid grid-cols-2 md:grid-cols-4 gap-3 text-sm">
                        {run.actual_temperature_c != null && (
                          <div className="p-2 bg-accent rounded">
                            <span className="text-muted-foreground">Temperature</span>
                            <p className="font-bold text-lg">{run.actual_temperature_c}°C</p>
                          </div>
                        )}
                        {run.actual_pressure_pa != null && (
                          <div className="p-2 bg-accent rounded">
                            <span className="text-muted-foreground">Pressure</span>
                            <p className="font-bold text-lg">{(run.actual_pressure_pa / 133.322).toFixed(2)} Torr</p>
                          </div>
                        )}
                        <div className="p-2 bg-accent rounded">
                          <span className="text-muted-foreground">Wafers</span>
                          <p className="font-bold text-lg">{run.wafer_ids?.length ?? "—"}</p>
                        </div>
                        {run.process_mode && (
                          <div className="p-2 bg-accent rounded">
                            <span className="text-muted-foreground">Mode</span>
                            <p className="font-bold text-sm">{run.process_mode.pressure_mode}</p>
                          </div>
                        )}
                      </div>
                    </div>
                  ))
                )}
              </div>
            </CardContent>
          </Card>
        </TabsContent>

        {/* Results Tab */}
        <TabsContent value="results">
          <Card>
            <CardHeader>
              <CardTitle>Process Results & Analytics</CardTitle>
              <CardDescription>CVD process outcomes and statistical analysis</CardDescription>
            </CardHeader>
            <CardContent>
              <div className="space-y-4">
                {dashboard && (
                  <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                    <div className="p-4 border rounded-lg">
                      <h4 className="font-medium mb-2">Run Statistics</h4>
                      <div className="space-y-2 text-sm">
                        <div className="flex justify-between">
                          <span className="text-muted-foreground">Recent Runs:</span>
                          <span className="font-bold">{dashboard.total_runs}</span>
                        </div>
                        <div className="flex justify-between">
                          <span className="text-muted-foreground">Completed:</span>
                          <span className="font-bold text-green-600">{dashboard.completed_runs}</span>
                        </div>
                        <div className="flex justify-between">
                          <span className="text-muted-foreground">Failed:</span>
                          <span className="font-bold text-red-600">{dashboard.failed_runs}</span>
                        </div>
                        <div className="flex justify-between">
                          <span className="text-muted-foreground">Success Rate:</span>
                          <span className="font-bold">{dashboard.completion_rate == null ? "—" : dashboard.completion_rate.toFixed(1) + "%"}</span>
                        </div>
                      </div>
                    </div>

                    <div className="p-4 border rounded-lg">
                      <h4 className="font-medium mb-2">Recipe Performance</h4>
                      <div className="space-y-2 text-sm">
                        <div className="flex justify-between">
                          <span className="text-muted-foreground">Approved recipes</span>
                          <span className="font-bold">{dashboard.approved_recipes}</span>
                        </div>
                        <div className="flex justify-between">
                          <span className="text-muted-foreground">Draft recipes</span>
                          <span className="font-bold">{dashboard.draft_recipes}</span>
                        </div>
                        <div className="flex justify-between">
                          <span className="text-muted-foreground">Loaded Recipes:</span>
                          <span className="font-bold">{dashboard.total_recipes}</span>
                        </div>
                      </div>
                    </div>

                    <div className="p-4 border rounded-lg">
                      <h4 className="font-medium mb-2">Equipment Status</h4>
                      <div className="space-y-2 text-sm">
                        <div className="flex justify-between">
                          <span className="text-muted-foreground">Process Modes:</span>
                          <span className="font-bold">{dashboard.process_modes}</span>
                        </div>
                        <div className="flex justify-between">
                          <span className="text-muted-foreground">Running:</span>
                          <span className="font-bold text-blue-600">{dashboard.running_runs}</span>
                        </div>
                        <div className="flex justify-between">
                          <span className="text-muted-foreground">Queued:</span>
                          <span className="font-bold text-gray-600">{dashboard.queued_runs}</span>
                        </div>
                      </div>
                    </div>
                  </div>
                )}

                <div className="p-4 border rounded-lg">
                  <h4 className="font-medium mb-3">Recent Completed Runs</h4>
                  <div className="space-y-2">
                    {runs
                      .filter(r => r.status?.toLowerCase() === 'succeeded')
                      .slice(0, 5)
                      .map((run) => (
                        <div key={run.id} className="flex items-center justify-between p-2 border rounded text-sm">
                          <div className="flex items-center gap-2">
                            <CheckCircle className="w-4 h-4 text-green-500" />
                            <span className="font-medium">{run.recipe?.name || `Run ${run.id.substring(0, 8)}`}</span>
                          </div>
                          <div className="flex flex-wrap items-center gap-4">
                            <span className="text-muted-foreground">{run.wafer_ids?.length ?? "—"} wafers</span>
                            {run.end_time && (
                              <span className="text-xs text-muted-foreground">
                                {new Date(run.end_time).toLocaleDateString()}
                              </span>
                            )}
                          </div>
                        </div>
                      ))}
                    {runs.filter(r => r.status?.toLowerCase() === 'succeeded').length === 0 && (
                      <p className="text-center text-muted-foreground py-4">No completed runs among the loaded records.</p>
                    )}
                  </div>
                </div>
              </div>
            </CardContent>
          </Card>
        </TabsContent>
      </Tabs>)}

      {/* New Run dialog (Phase 6.4) — POST /api/v1/cvd/runs; the worker
          executes it end-to-end. */}
      <MesFormDialog
        open={canEdit && runRecipe !== null}
        onClose={() => { if (!launchPending.current) setRunRecipe(null) }}
        title={`Run recipe: ${runRecipe?.name ?? ''}`}
        submitLabel="Start Run"
        fields={[
          {
            name: 'process_mode_id',
            label: 'Process mode',
            type: 'select',
            required: true,
            options: runRecipe ? [{
              value: runRecipe.process_mode_id,
              label: recipeMode?.id === runRecipe.process_mode_id ? recipeMode.name : runRecipe.process_mode_id,
            }] : [],
          },
          {
            name: 'instrument_id',
            label: 'Instrument',
            type: 'select',
            required: true,
            options: instruments.map(i => ({ value: i.id, label: i.name })),
          },
        ]}
        onSubmit={async values => {
          const tool = String(values.instrument_id)
          if (!canEdit || runRecipe?.status !== 'approved' || runRecipe.process_mode_id !== String(values.process_mode_id) ||
              !instruments.some(t => t.id === tool)) throw new Error('Check the recipe, mode and registered instrument.')
          if (launchPending.current) throw new Error('Submission already in progress.')
          launchPending.current = true
          try {
            const changed = await recheckSelection(runRecipe, tool, organizationId, current)
            if (!current()) throw new Error('Your session changed. Reopen this form.')
            if (changed === 'recipe') throw new Error('Could not confirm recipe approval. Refresh and review the recipe again.')
            if (changed === 'tool') throw new Error('An idle instrument could not be confirmed.')
            await cvdApi.createRun({
              cvd_recipe_id: runRecipe.id,
              process_mode_id: runRecipe.process_mode_id,
              instrument_id: tool,
            })
            if (current()) await loadData()
          } finally {
            launchPending.current = false
          }
        }}
      />
    </div>
  )
}

export default CVDMES
