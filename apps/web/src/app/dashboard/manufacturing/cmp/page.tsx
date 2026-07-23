'use client'

/**
 * CMP Manufacturing Execution System
 * Production-grade CMP planarization MES interface
 */

import React, { useEffect, useState } from 'react'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { Button } from '@/components/ui/button'
import { Badge } from '@/components/ui/badge'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'
import { Activity, Plus, Disc, BarChart3, Factory, TrendingUp } from 'lucide-react'
import { getAccessToken } from '@/lib/api-client'
import { MesFormDialog, mesPost, useAuthedList } from '@/components/manufacturing/mes-crud'

/** CMP tool/platen/head/recipe rows (services/analysis/app/modules/cmp/schemas.py). */
interface CMPToolItem {
  id: number
  name: string
  oem: string
  model: string
  location?: string | null
  tool_type: string
}
interface CMPPlatenItem {
  id: number
  tool_id: number
  name: string
  platen_role: string
}
interface CMPHeadItem {
  id: number
  tool_id: number
  name: string
  carrier_type: string
}
interface CMPRecipeItem {
  id: number
  tool_id: number
  name: string
  layer_type: string
  total_polish_time_s: number
  target_removal_nm?: number | null
}

/** Health payload from GET /api/cmp/health
 *  (services/analysis/app/modules/cmp/routers.py). */
interface CMPHealth {
  status: string
  module: string
  database?: string
}

interface CMPHealthState {
  health: CMPHealth | null
  loading: boolean
  error: string | null
}

/** Shared loader for GET /api/cmp/health, reused by the Runs tab panel and
 *  the System Status card so both reflect the same real backend probe. */
function useCmpHealth(): CMPHealthState {
  const [health, setHealth] = useState<CMPHealth | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    let cancelled = false
    async function load() {
      setLoading(true)
      setError(null)
      try {
        // Health is public; the bearer token is harmless if present.
        const res = await fetch('/api/cmp/health', {
          headers: { Authorization: `Bearer ${getAccessToken()}` },
        })
        if (!res.ok) {
          throw new Error(`Request failed (${res.status})`)
        }
        const data: CMPHealth = await res.json()
        if (!cancelled) setHealth(data)
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : 'Failed to reach CMP service')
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

  return { health, loading, error }
}

/** Run row from GET /api/cmp/runs (Phase 1.4 — the endpoint now exists). */
interface CMPRunRow {
  id: number
  lot_id: string
  tool_id: number
  status: string
  wafer_count: number
  device_layer?: string | null
  start_time: string
  mean_removal_nm?: number | null
}

function CMPRunsPanel() {
  const [runs, setRuns] = useState<CMPRunRow[] | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    let cancelled = false
    fetch('/api/cmp/runs?limit=50', {
      headers: { Authorization: `Bearer ${getAccessToken()}` },
    })
      .then(async (res) => {
        if (!res.ok) throw new Error(`Request failed (${res.status})`)
        const data = await res.json()
        if (!cancelled) setRuns(data.runs ?? [])
      })
      .catch((err) => {
        if (!cancelled) setError(err instanceof Error ? err.message : 'Failed to load runs')
      })
    return () => {
      cancelled = true
    }
  }, [])

  if (error)
    return <p className="text-sm text-red-600 dark:text-red-400">Could not load runs: {error}</p>
  if (runs === null)
    return <p className="text-sm text-gray-600 dark:text-gray-400">Loading runs…</p>
  if (runs.length === 0)
    return (
      <div className="space-y-3">
        <CMPStatusPanel />
        <p className="text-sm text-gray-600 dark:text-gray-400">
          No CMP runs ingested yet — runs appear here once ingested via the CMP ingestion API.
        </p>
      </div>
    )
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-sm">
        <thead>
          <tr className="border-b text-left text-gray-600 dark:text-gray-400">
            <th className="py-2 pr-4">Run</th>
            <th className="py-2 pr-4">Lot</th>
            <th className="py-2 pr-4">Tool</th>
            <th className="py-2 pr-4">Layer</th>
            <th className="py-2 pr-4">Wafers</th>
            <th className="py-2 pr-4">Mean removal (nm)</th>
            <th className="py-2 pr-4">Started</th>
            <th className="py-2">Status</th>
          </tr>
        </thead>
        <tbody>
          {runs.map((r) => (
            <tr key={r.id} className="border-b last:border-0">
              <td className="py-2 pr-4 font-mono">#{r.id}</td>
              <td className="py-2 pr-4">{r.lot_id}</td>
              <td className="py-2 pr-4">{r.tool_id}</td>
              <td className="py-2 pr-4">{r.device_layer ?? '—'}</td>
              <td className="py-2 pr-4">{r.wafer_count}</td>
              <td className="py-2 pr-4">
                {r.mean_removal_nm != null ? r.mean_removal_nm.toFixed(1) : '—'}
              </td>
              <td className="py-2 pr-4">{new Date(r.start_time).toLocaleString()}</td>
              <td className="py-2">
                <Badge variant="secondary">{r.status}</Badge>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

function CMPStatusPanel() {
  const { health, loading, error } = useCmpHealth()

  const operational = health?.status === 'healthy'

  return (
    <div className="space-y-3">
      <div className="flex items-center justify-between p-3 bg-gray-50 dark:bg-gray-800 rounded-lg">
        <span className="text-sm font-medium">CMP analytics service</span>
        {loading ? (
          <span className="text-sm text-gray-600 dark:text-gray-400">Checking…</span>
        ) : error ? (
          <Badge variant="destructive">Unreachable</Badge>
        ) : operational ? (
          <Badge variant="secondary">operational</Badge>
        ) : (
          <Badge variant="destructive">degraded</Badge>
        )}
      </div>
      {error ? (
        <p className="text-sm text-red-600 dark:text-red-400">
          Could not reach the CMP service: {error}
        </p>
      ) : !loading && operational ? (
        <p className="text-sm text-gray-600 dark:text-gray-400">
          CMP analytics service: operational. No CMP runs ingested yet. Runs are
          ingested via the CMP ingestion API and then queried by run ID.
        </p>
      ) : null}
    </div>
  )
}

/** Real health badge for the System Status card, backed by GET /api/cmp/health. */
function CMPSystemStatus() {
  const { health, loading, error } = useCmpHealth()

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
          <span className="text-sm font-medium">CMP analytics service</span>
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
          Could not reach the CMP service: {error}
        </p>
      ) : null}
      <div className="mt-4 p-3 bg-blue-50 dark:bg-blue-900/20 rounded-lg">
        <p className="text-sm text-blue-800 dark:text-blue-300">
          <strong>API Endpoint:</strong> <code>/api/cmp/</code>
        </p>
      </div>
    </>
  )
}

export default function CMPManufacturingPage() {
  const [activeTab, setActiveTab] = useState('polishers')
  const tools = useAuthedList<CMPToolItem>('/api/cmp/tools')
  const recipes = useAuthedList<CMPRecipeItem>('/api/cmp/recipes')
  const [showAddTool, setShowAddTool] = useState(false)
  const [showNewRecipe, setShowNewRecipe] = useState(false)
  const [showNewRun, setShowNewRun] = useState(false)
  // Platens/heads for the selected tool feed the recipe + run dialogs.
  const [crudToolId, setCrudToolId] = useState<number | null>(null)
  const platens = useAuthedList<CMPPlatenItem>(
    crudToolId ? `/api/cmp/tools/${crudToolId}/platens` : '/api/cmp/tools/0/platens'
  )
  const heads = useAuthedList<CMPHeadItem>(
    crudToolId ? `/api/cmp/tools/${crudToolId}/heads` : '/api/cmp/tools/0/heads'
  )

  return (
    <div className="min-h-screen bg-gray-50 dark:bg-gray-900">
      {/* Header */}
      <div className="bg-white dark:bg-gray-800 border-b border-gray-200 dark:border-gray-700">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-6">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-3">
              <div className="p-2 bg-gradient-to-r from-cyan-500 to-teal-500 rounded-lg">
                <Disc className="w-6 h-6 text-white" />
              </div>
              <div>
                <h1 className="text-2xl font-bold text-gray-900 dark:text-white">
                  CMP Manufacturing
                </h1>
                <p className="text-sm text-gray-600 dark:text-gray-400">
                  Production CMP planarization platform with real-time monitoring
                </p>
              </div>
            </div>
            <div className="flex gap-2">
              <Button
                variant="outline"
                size="sm"
                onClick={() => {
                  tools.reload()
                  recipes.reload()
                }}
              >
                <Activity className="w-4 h-4 mr-2" />
                Refresh
              </Button>
              <Button size="sm" onClick={() => setShowNewRun(true)} data-testid="cmp-new-run">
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
              <CardTitle className="text-sm font-medium">Polishers</CardTitle>
              <Factory className="w-4 h-4 text-gray-500" />
            </CardHeader>
            <CardContent>
              <div className="text-2xl font-bold">—</div>
              <p className="text-xs text-gray-500">CMP polishing tools</p>
            </CardContent>
          </Card>

          <Card>
            <CardHeader className="flex flex-row items-center justify-between pb-2">
              <CardTitle className="text-sm font-medium">Runs</CardTitle>
              <Activity className="w-4 h-4 text-gray-500" />
            </CardHeader>
            <CardContent>
              <div className="text-2xl font-bold">—</div>
              <p className="text-xs text-gray-500">Total polish runs</p>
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
            <TabsTrigger value="polishers">Polishers</TabsTrigger>
            <TabsTrigger value="runs">Runs</TabsTrigger>
            <TabsTrigger value="recipes">Recipes</TabsTrigger>
            <TabsTrigger value="analytics">Analytics</TabsTrigger>
            <TabsTrigger value="spc">SPC</TabsTrigger>
          </TabsList>

          <TabsContent value="polishers">
            <Card>
              <CardHeader className="flex flex-row items-center justify-between">
                <CardTitle>CMP Polishing Tools</CardTitle>
                <Button size="sm" onClick={() => setShowAddTool(true)} data-testid="cmp-add-tool">
                  <Plus className="w-4 h-4 mr-2" />
                  Add CMP Polisher
                </Button>
              </CardHeader>
              <CardContent>
                {tools.loading ? (
                  <p className="text-sm text-gray-500 py-8 text-center">Loading tools…</p>
                ) : tools.error ? (
                  <p className="text-sm text-red-600 py-8 text-center">{tools.error}</p>
                ) : tools.items.length === 0 ? (
                  <div className="text-center py-12">
                    <Disc className="w-12 h-12 text-gray-400 mx-auto mb-4" />
                    <h3 className="text-lg font-semibold mb-2">No Polishers Configured</h3>
                    <p className="text-gray-600 dark:text-gray-400 mb-4">
                      Configure CMP polishers to start monitoring planarization processes
                    </p>
                    <Button onClick={() => setShowAddTool(true)}>
                      <Plus className="w-4 h-4 mr-2" />
                      Add CMP Polisher
                    </Button>
                  </div>
                ) : (
                  <div className="divide-y divide-gray-100 dark:divide-gray-800">
                    {tools.items.map(t => (
                      <div key={t.id} className="flex items-center justify-between py-3">
                        <div>
                          <p className="font-medium text-sm">{t.name}</p>
                          <p className="text-xs text-gray-500">
                            {t.oem} {t.model}
                            {t.location ? ` · ${t.location}` : ''}
                          </p>
                        </div>
                        <Badge variant="outline">{t.tool_type}</Badge>
                      </div>
                    ))}
                  </div>
                )}
              </CardContent>
            </Card>
          </TabsContent>

          <TabsContent value="runs">
            <Card>
              <CardHeader>
                <CardTitle>Polishing Runs</CardTitle>
              </CardHeader>
              <CardContent>
                <CMPRunsPanel />
              </CardContent>
            </Card>
          </TabsContent>

          <TabsContent value="recipes">
            <Card>
              <CardHeader className="flex flex-row items-center justify-between">
                <CardTitle>CMP Recipes</CardTitle>
                <Button
                  size="sm"
                  onClick={() => setShowNewRecipe(true)}
                  data-testid="cmp-create-recipe"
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
                      Create CMP recipes to standardize planarization processes
                    </p>
                    <Button onClick={() => setShowNewRecipe(true)}>
                      <Plus className="w-4 h-4 mr-2" />
                      Create Recipe
                    </Button>
                  </div>
                ) : (
                  <div className="divide-y divide-gray-100 dark:divide-gray-800">
                    {recipes.items.map(r => (
                      <div key={r.id} className="flex items-center justify-between py-3">
                        <div>
                          <p className="font-medium text-sm">{r.name}</p>
                          <p className="text-xs text-gray-500">
                            {r.total_polish_time_s}s polish
                            {r.target_removal_nm ? ` · ${r.target_removal_nm} nm target` : ''}
                          </p>
                        </div>
                        <Badge variant="outline">{r.layer_type}</Badge>
                      </div>
                    ))}
                  </div>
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
                    <h4 className="font-semibold mb-2">Removal Rate</h4>
                    <p className="text-sm text-gray-600 dark:text-gray-400">
                      Material removal rate tracking and optimization
                    </p>
                  </div>
                  <div className="border border-gray-200 dark:border-gray-700 rounded-lg p-4">
                    <h4 className="font-semibold mb-2">Uniformity</h4>
                    <p className="text-sm text-gray-600 dark:text-gray-400">
                      Within-wafer and wafer-to-wafer uniformity
                    </p>
                  </div>
                  <div className="border border-gray-200 dark:border-gray-700 rounded-lg p-4">
                    <h4 className="font-semibold mb-2">Defectivity</h4>
                    <p className="text-sm text-gray-600 dark:text-gray-400">
                      Defect count and classification analysis
                    </p>
                  </div>
                  <div className="border border-gray-200 dark:border-gray-700 rounded-lg p-4">
                    <h4 className="font-semibold mb-2">Consumables</h4>
                    <p className="text-sm text-gray-600 dark:text-gray-400">
                      Pad and slurry usage tracking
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
            <CMPSystemStatus />
          </CardContent>
        </Card>
      </div>

      {/* CRUD dialogs (Phase 6.3) — backend: /api/cmp/tools|recipes|runs */}
      <MesFormDialog
        open={showAddTool}
        onClose={() => setShowAddTool(false)}
        title="Add CMP Polisher"
        submitLabel="Add Tool"
        fields={[
          { name: 'name', label: 'Tool name', type: 'text', required: true, placeholder: 'Reflexion-2' },
          { name: 'oem', label: 'OEM', type: 'text', required: true, placeholder: 'Applied Materials' },
          { name: 'model', label: 'Model', type: 'text', required: true, placeholder: 'Reflexion LK' },
          {
            name: 'tool_type',
            label: 'Tool type',
            type: 'select',
            required: true,
            options: [
              { value: 'polisher', label: 'Polisher' },
              { value: 'cleaner', label: 'Cleaner' },
              { value: 'polisher_cleaner_cluster', label: 'Polisher + cleaner cluster' },
            ],
          },
          { name: 'location', label: 'Location', type: 'text', placeholder: 'Bay 5' },
        ]}
        onSubmit={async values => {
          await mesPost('/api/cmp/tools', values)
          tools.reload()
        }}
      />

      <MesFormDialog
        open={showNewRecipe}
        onClose={() => setShowNewRecipe(false)}
        title="Create CMP Recipe"
        submitLabel="Create Recipe"
        fields={[
          {
            name: 'tool_id',
            label: 'Tool',
            type: 'select',
            required: true,
            parse: raw => Number(raw),
            onChange: raw => setCrudToolId(raw ? Number(raw) : null),
            options: tools.items.map(t => ({ value: String(t.id), label: t.name })),
          },
          {
            name: 'platen_id',
            label: 'Platen',
            type: 'select',
            required: true,
            parse: raw => Number(raw),
            options: platens.items.map(pl => ({ value: String(pl.id), label: `${pl.name} (${pl.platen_role})` })),
          },
          {
            name: 'head_id',
            label: 'Head',
            type: 'select',
            required: true,
            parse: raw => Number(raw),
            options: heads.items.map(h => ({ value: String(h.id), label: `${h.name} (${h.carrier_type})` })),
          },
          { name: 'name', label: 'Recipe name', type: 'text', required: true },
          {
            name: 'layer_type',
            label: 'Layer',
            type: 'select',
            required: true,
            // exact LayerType enum VALUES (mixed case) — the backend 422s on
            // the uppercase member names
            options: ['ILD', 'STI', 'PMD', 'IMD', 'Cu_bulk', 'Cu_barrier', 'W_bulk', 'W_barrier', 'poly'].map(
              v => ({ value: v, label: v })
            ),
          },
          { name: 'total_polish_time_s', label: 'Polish time (s)', type: 'number', required: true },
          { name: 'target_removal_nm', label: 'Target removal (nm)', type: 'number' },
        ]}
        onSubmit={async values => {
          await mesPost('/api/cmp/recipes', values)
          recipes.reload()
        }}
      />

      <MesFormDialog
        open={showNewRun}
        onClose={() => setShowNewRun(false)}
        title="Log CMP Run"
        submitLabel="Log Run"
        fields={[
          {
            name: 'tool_id',
            label: 'Tool',
            type: 'select',
            required: true,
            parse: raw => Number(raw),
            onChange: raw => setCrudToolId(raw ? Number(raw) : null),
            options: tools.items.map(t => ({ value: String(t.id), label: t.name })),
          },
          {
            name: 'platen_id',
            label: 'Platen',
            type: 'select',
            required: true,
            parse: raw => Number(raw),
            options: platens.items.map(pl => ({ value: String(pl.id), label: pl.name })),
          },
          {
            name: 'head_id',
            label: 'Head',
            type: 'select',
            required: true,
            parse: raw => Number(raw),
            options: heads.items.map(h => ({ value: String(h.id), label: h.name })),
          },
          {
            name: 'recipe_id',
            label: 'Recipe (optional)',
            type: 'select',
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
              { value: 'in_progress', label: 'In progress' },
              { value: 'aborted', label: 'Aborted' },
              { value: 'hold', label: 'Hold' },
            ],
          },
        ]}
        onSubmit={async values => {
          await mesPost('/api/cmp/runs', values)
        }}
      />
    </div>
  )
}
