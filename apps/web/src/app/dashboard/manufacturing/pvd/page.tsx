'use client'

/**
 * PVD Manufacturing Execution System
 * Production-grade PVD deposition MES interface
 */

import React, { useEffect, useState } from 'react'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { Button } from '@/components/ui/button'
import { Badge } from '@/components/ui/badge'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from '@/components/ui/table'
import { Activity, Plus, Layers, BarChart3, Factory, TrendingUp } from 'lucide-react'
import { getAccessToken } from '@/lib/api-client'
import { MesFormDialog, mesPost, useAuthedList } from '@/components/manufacturing/mes-crud'

/** PVD tool/chamber/recipe rows (services/analysis/app/modules/pvd/schemas.py). */
interface PVDToolItem {
  id: number
  name: string
  oem: string
  model: string
  location?: string | null
  tool_type: string
}
interface PVDChamberItem {
  id: number
  tool_id: number
  name: string
  chamber_type: string
}
interface PVDRecipeItem {
  id: number
  chamber_id: number
  name: string
  film_name: string
  layer_name?: string | null
  power_w?: number | null
  pressure_mtorr?: number | null
  nominal_thickness_nm?: number | null
}

/** Compact PVD run as returned by GET /api/pvd/runs
 *  (services/analysis/app/modules/pvd/schemas.py:RunListItem). */
interface RunListItem {
  id: number
  lot_id: string
  chamber_id: number
  recipe_id: number
  wafer_count: number
  start_time: string
  end_time: string | null
  status: string
}

/** Health payload from GET /api/pvd/health
 *  (services/analysis/app/modules/pvd/routers.py). */
interface PVDHealth {
  status: string
  module: string
  database?: string
}

interface RunsState {
  runs: RunListItem[]
  loading: boolean
  error: string | null
}

/** Shared loader for GET /api/pvd/runs so the Runs KPI and the runs table
 *  both reflect the same real backend data without double-fetching. */
function usePvdRuns(): RunsState & { reload: () => void } {
  const [runs, setRuns] = useState<RunListItem[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [tick, setTick] = useState(0)

  useEffect(() => {
    let cancelled = false
    async function load() {
      setLoading(true)
      setError(null)
      try {
        const res = await fetch('/api/pvd/runs', {
          headers: { Authorization: `Bearer ${getAccessToken()}` },
        })
        if (!res.ok) {
          throw new Error(`Request failed (${res.status})`)
        }
        const data: RunListItem[] = await res.json()
        if (!cancelled) setRuns(data)
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : 'Failed to load PVD runs')
        }
      } finally {
        if (!cancelled) setLoading(false)
      }
    }
    load()
    return () => {
      cancelled = true
    }
  }, [tick])

  return { runs, loading, error, reload: () => setTick(t => t + 1) }
}

function PVDRunsTable({ runs, loading, error }: RunsState) {
  if (loading) {
    return (
      <p className="text-sm text-gray-600 dark:text-gray-400 py-6">Loading PVD runs…</p>
    )
  }

  if (error) {
    return (
      <p className="text-sm text-red-600 dark:text-red-400 py-6">
        Could not load PVD runs: {error}
      </p>
    )
  }

  if (runs.length === 0) {
    return (
      <div className="text-center py-12">
        <Activity className="w-12 h-12 text-gray-400 mx-auto mb-4" />
        <h3 className="text-lg font-semibold mb-2">No Runs Available</h3>
        <p className="text-gray-600 dark:text-gray-400">
          No PVD runs yet — runs appear here once ingested.
        </p>
      </div>
    )
  }

  return (
    <Table>
      <TableHeader>
        <TableRow>
          <TableHead>Lot</TableHead>
          <TableHead>Chamber</TableHead>
          <TableHead>Recipe</TableHead>
          <TableHead>Wafers</TableHead>
          <TableHead>Start</TableHead>
          <TableHead>Status</TableHead>
        </TableRow>
      </TableHeader>
      <TableBody>
        {runs.map((run) => (
          <TableRow key={run.id}>
            <TableCell className="font-medium">{run.lot_id}</TableCell>
            <TableCell>{run.chamber_id}</TableCell>
            <TableCell>{run.recipe_id}</TableCell>
            <TableCell>{run.wafer_count}</TableCell>
            <TableCell>
              {run.start_time ? new Date(run.start_time).toLocaleString() : '—'}
            </TableCell>
            <TableCell>
              <Badge variant="secondary">{run.status}</Badge>
            </TableCell>
          </TableRow>
        ))}
      </TableBody>
    </Table>
  )
}

/** Real health badge for the System Status card, backed by GET /api/pvd/health. */
function PVDSystemStatus() {
  const [health, setHealth] = useState<PVDHealth | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    let cancelled = false
    async function load() {
      setLoading(true)
      setError(null)
      try {
        const res = await fetch('/api/pvd/health', {
          headers: { Authorization: `Bearer ${getAccessToken()}` },
        })
        if (!res.ok) {
          throw new Error(`Request failed (${res.status})`)
        }
        const data: PVDHealth = await res.json()
        if (!cancelled) setHealth(data)
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : 'Failed to reach PVD service')
        }
      } finally {
        if (!cancelled) setLoading(false)
      }
    }
    load()
    return () => {
      cancelled = true
    }
  }, [])

  const operational = health?.status === 'healthy'
  const moduleBadge = loading ? (
    <span className="text-sm text-gray-600 dark:text-gray-400">Checking…</span>
  ) : error ? (
    <Badge variant="destructive">Unreachable</Badge>
  ) : operational ? (
    <Badge variant="secondary">operational</Badge>
  ) : (
    <Badge variant="destructive">degraded</Badge>
  )

  return (
    <>
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        <div className="flex items-center justify-between p-3 bg-gray-50 dark:bg-gray-800 rounded-lg">
          <span className="text-sm font-medium">PVD analytics service</span>
          {moduleBadge}
        </div>
        {!loading && !error && health?.database ? (
          <div className="flex items-center justify-between p-3 bg-gray-50 dark:bg-gray-800 rounded-lg">
            <span className="text-sm font-medium">Database</span>
            {health.database === 'connected' ? (
              <Badge variant="secondary">connected</Badge>
            ) : (
              <Badge variant="destructive">{health.database}</Badge>
            )}
          </div>
        ) : null}
      </div>
      {error ? (
        <p className="mt-3 text-sm text-red-600 dark:text-red-400">
          Could not reach the PVD service: {error}
        </p>
      ) : null}
      <div className="mt-4 p-3 bg-blue-50 dark:bg-blue-900/20 rounded-lg">
        <p className="text-sm text-blue-800 dark:text-blue-300">
          <strong>API Endpoint:</strong> <code>/api/pvd/</code>
        </p>
      </div>
    </>
  )
}

export default function PVDManufacturingPage() {
  const [activeTab, setActiveTab] = useState('tools')
  const runsState = usePvdRuns()
  const tools = useAuthedList<PVDToolItem>('/api/pvd/tools')
  const chambers = useAuthedList<PVDChamberItem>('/api/pvd/chambers')
  const recipes = useAuthedList<PVDRecipeItem>('/api/pvd/recipes')
  const [showAddTool, setShowAddTool] = useState(false)
  const [showNewRecipe, setShowNewRecipe] = useState(false)
  const [showNewRun, setShowNewRun] = useState(false)

  /** Runs KPI: real count from /api/pvd/runs (… while loading, — on error). */
  const runsKpi = runsState.loading ? '…' : runsState.error ? '—' : runsState.runs.length

  return (
    <div className="min-h-screen bg-gray-50 dark:bg-gray-900">
      {/* Header */}
      <div className="bg-white dark:bg-gray-800 border-b border-gray-200 dark:border-gray-700">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-6">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-3">
              <div className="p-2 bg-gradient-to-r from-purple-500 to-indigo-500 rounded-lg">
                <Layers className="w-6 h-6 text-white" />
              </div>
              <div>
                <h1 className="text-2xl font-bold text-gray-900 dark:text-white">
                  PVD Manufacturing
                </h1>
                <p className="text-sm text-gray-600 dark:text-gray-400">
                  Production PVD deposition platform with real-time monitoring
                </p>
              </div>
            </div>
            <div className="flex gap-2">
              <Button
                variant="outline"
                size="sm"
                onClick={() => {
                  runsState.reload()
                  tools.reload()
                  recipes.reload()
                }}
              >
                <Activity className="w-4 h-4 mr-2" />
                Refresh
              </Button>
              <Button size="sm" onClick={() => setShowNewRun(true)} data-testid="pvd-new-run">
                <Plus className="w-4 h-4 mr-2" />
                New Run
              </Button>
            </div>
          </div>
        </div>
      </div>

      {/* Main Content */}
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-6">
        {/* KPI Cards */}
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4 mb-6">
          <Card>
            <CardHeader className="flex flex-row items-center justify-between pb-2">
              <CardTitle className="text-sm font-medium">Tools</CardTitle>
              <Factory className="w-4 h-4 text-gray-500" />
            </CardHeader>
            <CardContent>
              <div className="text-2xl font-bold">—</div>
              <p className="text-xs text-gray-500">PVD deposition tools</p>
            </CardContent>
          </Card>

          <Card>
            <CardHeader className="flex flex-row items-center justify-between pb-2">
              <CardTitle className="text-sm font-medium">Runs</CardTitle>
              <Activity className="w-4 h-4 text-gray-500" />
            </CardHeader>
            <CardContent>
              <div className="text-2xl font-bold">{runsKpi}</div>
              <p className="text-xs text-gray-500">Total deposition runs</p>
            </CardContent>
          </Card>

          <Card>
            <CardHeader className="flex flex-row items-center justify-between pb-2">
              <CardTitle className="text-sm font-medium">Recipes</CardTitle>
              <BarChart3 className="w-4 h-4 text-gray-500" />
            </CardHeader>
            <CardContent>
              <div className="text-2xl font-bold">—</div>
              <p className="text-xs text-gray-500">Active recipes</p>
            </CardContent>
          </Card>

          <Card>
            <CardHeader className="flex flex-row items-center justify-between pb-2">
              <CardTitle className="text-sm font-medium">Yield</CardTitle>
              <TrendingUp className="w-4 h-4 text-gray-500" />
            </CardHeader>
            <CardContent>
              <div className="text-2xl font-bold">—</div>
              <p className="text-xs text-gray-500">Overall process yield</p>
            </CardContent>
          </Card>
        </div>

        {/* Main Tabs */}
        <Tabs value={activeTab} onValueChange={setActiveTab} className="space-y-4">
          <TabsList>
            <TabsTrigger value="tools">Tools</TabsTrigger>
            <TabsTrigger value="runs">Runs</TabsTrigger>
            <TabsTrigger value="recipes">Recipes</TabsTrigger>
            <TabsTrigger value="analytics">Analytics</TabsTrigger>
            <TabsTrigger value="spc">SPC</TabsTrigger>
          </TabsList>

          <TabsContent value="tools">
            <Card>
              <CardHeader className="flex flex-row items-center justify-between">
                <CardTitle>PVD Deposition Tools</CardTitle>
                <Button size="sm" onClick={() => setShowAddTool(true)} data-testid="pvd-add-tool">
                  <Plus className="w-4 h-4 mr-2" />
                  Add PVD Tool
                </Button>
              </CardHeader>
              <CardContent>
                {tools.loading ? (
                  <p className="text-sm text-gray-500 py-8 text-center">Loading tools…</p>
                ) : tools.error ? (
                  <p className="text-sm text-red-600 py-8 text-center">{tools.error}</p>
                ) : tools.items.length === 0 ? (
                  <div className="text-center py-12">
                    <Layers className="w-12 h-12 text-gray-400 mx-auto mb-4" />
                    <h3 className="text-lg font-semibold mb-2">No Tools Configured</h3>
                    <p className="text-gray-600 dark:text-gray-400 mb-4">
                      Configure PVD tools to start monitoring deposition processes
                    </p>
                    <Button onClick={() => setShowAddTool(true)}>
                      <Plus className="w-4 h-4 mr-2" />
                      Add PVD Tool
                    </Button>
                  </div>
                ) : (
                  <Table>
                    <TableHeader>
                      <TableRow>
                        <TableHead>Name</TableHead>
                        <TableHead>OEM</TableHead>
                        <TableHead>Model</TableHead>
                        <TableHead>Type</TableHead>
                        <TableHead>Location</TableHead>
                      </TableRow>
                    </TableHeader>
                    <TableBody>
                      {tools.items.map(t => (
                        <TableRow key={t.id}>
                          <TableCell className="font-medium">{t.name}</TableCell>
                          <TableCell>{t.oem}</TableCell>
                          <TableCell>{t.model}</TableCell>
                          <TableCell>
                            <Badge variant="outline">{t.tool_type}</Badge>
                          </TableCell>
                          <TableCell>{t.location ?? '—'}</TableCell>
                        </TableRow>
                      ))}
                    </TableBody>
                  </Table>
                )}
              </CardContent>
            </Card>
          </TabsContent>

          <TabsContent value="runs">
            <Card>
              <CardHeader>
                <CardTitle>Deposition Runs</CardTitle>
              </CardHeader>
              <CardContent>
                <PVDRunsTable {...runsState} />
              </CardContent>
            </Card>
          </TabsContent>

          <TabsContent value="recipes">
            <Card>
              <CardHeader className="flex flex-row items-center justify-between">
                <CardTitle>PVD Recipes</CardTitle>
                <Button
                  size="sm"
                  onClick={() => setShowNewRecipe(true)}
                  data-testid="pvd-create-recipe"
                >
                  <Plus className="w-4 h-4 mr-2" />
                  Create Recipe
                </Button>
              </CardHeader>
              <CardContent>
                {recipes.loading ? (
                  <p className="text-sm text-gray-500 py-8 text-center">Loading recipes…</p>
                ) : recipes.error ? (
                  <p className="text-sm text-red-600 py-8 text-center">{recipes.error}</p>
                ) : recipes.items.length === 0 ? (
                  <div className="text-center py-12">
                    <BarChart3 className="w-12 h-12 text-gray-400 mx-auto mb-4" />
                    <h3 className="text-lg font-semibold mb-2">No Recipes Configured</h3>
                    <p className="text-gray-600 dark:text-gray-400 mb-4">
                      Create PVD recipes to standardize deposition processes
                    </p>
                    <Button onClick={() => setShowNewRecipe(true)}>
                      <Plus className="w-4 h-4 mr-2" />
                      Create Recipe
                    </Button>
                  </div>
                ) : (
                  <Table>
                    <TableHeader>
                      <TableRow>
                        <TableHead>Name</TableHead>
                        <TableHead>Film</TableHead>
                        <TableHead>Layer</TableHead>
                        <TableHead>Power (W)</TableHead>
                        <TableHead>Pressure (mTorr)</TableHead>
                        <TableHead>Target (nm)</TableHead>
                      </TableRow>
                    </TableHeader>
                    <TableBody>
                      {recipes.items.map(r => (
                        <TableRow key={r.id}>
                          <TableCell className="font-medium">{r.name}</TableCell>
                          <TableCell>{r.film_name}</TableCell>
                          <TableCell>{r.layer_name ?? '—'}</TableCell>
                          <TableCell>{r.power_w ?? '—'}</TableCell>
                          <TableCell>{r.pressure_mtorr ?? '—'}</TableCell>
                          <TableCell>{r.nominal_thickness_nm ?? '—'}</TableCell>
                        </TableRow>
                      ))}
                    </TableBody>
                  </Table>
                )}
              </CardContent>
            </Card>
          </TabsContent>

          <TabsContent value="analytics">
            <Card>
              <CardHeader>
                <CardTitle>Process Analytics</CardTitle>
              </CardHeader>
              <CardContent>
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                  <div className="border border-gray-200 dark:border-gray-700 rounded-lg p-4">
                    <h4 className="font-semibold mb-2">Film Thickness</h4>
                    <p className="text-sm text-gray-600 dark:text-gray-400">
                      Thickness uniformity and distribution analysis
                    </p>
                  </div>
                  <div className="border border-gray-200 dark:border-gray-700 rounded-lg p-4">
                    <h4 className="font-semibold mb-2">Deposition Rate</h4>
                    <p className="text-sm text-gray-600 dark:text-gray-400">
                      Rate tracking and process optimization
                    </p>
                  </div>
                  <div className="border border-gray-200 dark:border-gray-700 rounded-lg p-4">
                    <h4 className="font-semibold mb-2">Film Stress</h4>
                    <p className="text-sm text-gray-600 dark:text-gray-400">
                      Stress measurement and monitoring
                    </p>
                  </div>
                  <div className="border border-gray-200 dark:border-gray-700 rounded-lg p-4">
                    <h4 className="font-semibold mb-2">Adhesion Quality</h4>
                    <p className="text-sm text-gray-600 dark:text-gray-400">
                      Adhesion testing and failure analysis
                    </p>
                  </div>
                </div>
              </CardContent>
            </Card>
          </TabsContent>

          <TabsContent value="spc">
            <Card>
              <CardHeader>
                <CardTitle>Statistical Process Control</CardTitle>
              </CardHeader>
              <CardContent>
                <p className="text-gray-600 dark:text-gray-400">
                  SPC charts and control limits will be displayed here once process data is collected.
                </p>
              </CardContent>
            </Card>
          </TabsContent>
        </Tabs>

        {/* API Status Card */}
        <Card className="mt-6">
          <CardHeader>
            <CardTitle>System Status</CardTitle>
          </CardHeader>
          <CardContent>
            <PVDSystemStatus />
          </CardContent>
        </Card>
      </div>

      {/* CRUD dialogs (Phase 6.3) — backend: /api/pvd/tools|recipes|runs */}
      <MesFormDialog
        open={showAddTool}
        onClose={() => setShowAddTool(false)}
        title="Add PVD Tool"
        submitLabel="Add Tool"
        fields={[
          { name: 'name', label: 'Tool name', type: 'text', required: true, placeholder: 'Endura-2' },
          { name: 'oem', label: 'OEM', type: 'text', required: true, placeholder: 'Applied Materials' },
          { name: 'model', label: 'Model', type: 'text', required: true, placeholder: 'Endura 5500' },
          {
            name: 'tool_type',
            label: 'Tool type',
            type: 'select',
            required: true,
            options: [
              { value: 'sputter_cluster', label: 'Sputter cluster' },
              { value: 'ebeam_evaporation', label: 'E-beam evaporation' },
              { value: 'ion_beam', label: 'Ion beam' },
              { value: 'magnetron_sputter', label: 'Magnetron sputter' },
              { value: 'reactive_sputter', label: 'Reactive sputter' },
            ],
          },
          { name: 'location', label: 'Location', type: 'text', placeholder: 'Bay 3' },
        ]}
        onSubmit={async values => {
          await mesPost('/api/pvd/tools', values)
          tools.reload()
          chambers.reload()
        }}
      />

      <MesFormDialog
        open={showNewRecipe}
        onClose={() => setShowNewRecipe(false)}
        title="Create PVD Recipe"
        submitLabel="Create Recipe"
        fields={[
          {
            name: 'chamber_id',
            label: 'Chamber',
            type: 'select',
            required: true,
            parse: raw => Number(raw),
            options: chambers.items.map(c => {
              const tool = tools.items.find(t => t.id === c.tool_id)
              return { value: String(c.id), label: `${tool?.name ?? `Tool ${c.tool_id}`} / ${c.name}` }
            }),
          },
          { name: 'name', label: 'Recipe name', type: 'text', required: true },
          { name: 'film_name', label: 'Film', type: 'text', required: true, placeholder: 'AlCu' },
          { name: 'layer_name', label: 'Layer', type: 'text', placeholder: 'M1' },
          { name: 'power_w', label: 'Power (W)', type: 'number' },
          { name: 'pressure_mtorr', label: 'Pressure (mTorr)', type: 'number' },
          { name: 'nominal_thickness_nm', label: 'Target thickness (nm)', type: 'number' },
        ]}
        onSubmit={async values => {
          await mesPost('/api/pvd/recipes', values)
          recipes.reload()
        }}
      />

      <MesFormDialog
        open={showNewRun}
        onClose={() => setShowNewRun(false)}
        title="Log PVD Run"
        submitLabel="Log Run"
        fields={[
          {
            name: 'tool_id',
            label: 'Tool',
            type: 'select',
            required: true,
            parse: raw => Number(raw),
            options: tools.items.map(t => ({ value: String(t.id), label: t.name })),
          },
          {
            name: 'chamber_id',
            label: 'Chamber',
            type: 'select',
            required: true,
            parse: raw => Number(raw),
            options: chambers.items.map(c => ({ value: String(c.id), label: `${c.name} (tool ${c.tool_id})` })),
          },
          {
            name: 'recipe_id',
            label: 'Recipe',
            type: 'select',
            required: true,
            parse: raw => Number(raw),
            options: recipes.items.map(r => ({ value: String(r.id), label: r.name })),
          },
          { name: 'lot_id', label: 'Lot ID', type: 'text', required: true, placeholder: 'LOT-1234' },
          { name: 'wafer_count', label: 'Wafer count', type: 'number', required: true },
          { name: 'start_time', label: 'Start time', type: 'datetime-local', required: true },
          { name: 'end_time', label: 'End time', type: 'datetime-local' },
          {
            name: 'status',
            label: 'Status',
            type: 'select',
            required: true,
            options: [
              { value: 'completed', label: 'Completed' },
              { value: 'running', label: 'Running' },
              { value: 'aborted', label: 'Aborted' },
              { value: 'hold', label: 'Hold' },
            ],
          },
        ]}
        onSubmit={async values => {
          await mesPost('/api/pvd/runs', values)
          runsState.reload()
        }}
      />
    </div>
  )
}
