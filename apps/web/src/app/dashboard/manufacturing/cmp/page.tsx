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
          <strong>API Endpoint:</strong> <code>http://localhost:8001/api/cmp/</code>
        </p>
      </div>
    </>
  )
}

export default function CMPManufacturingPage() {
  const [activeTab, setActiveTab] = useState('polishers')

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
              <Button variant="outline" size="sm">
                <Activity className="w-4 h-4 mr-2" />
                Refresh
              </Button>
              <Button size="sm">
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
              <CardHeader>
                <CardTitle>CMP Polishing Tools</CardTitle>
              </CardHeader>
              <CardContent>
                <div className="text-center py-12">
                  <Disc className="w-12 h-12 text-gray-400 mx-auto mb-4" />
                  <h3 className="text-lg font-semibold mb-2">No Polishers Configured</h3>
                  <p className="text-gray-600 dark:text-gray-400 mb-4">
                    Configure CMP polishers to start monitoring planarization processes
                  </p>
                  <Button>
                    <Plus className="w-4 h-4 mr-2" />
                    Add CMP Polisher
                  </Button>
                </div>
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
              <CardHeader>
                <CardTitle>CMP Recipes</CardTitle>
              </CardHeader>
              <CardContent>
                <div className="text-center py-12">
                  <BarChart3 className="w-12 h-12 text-gray-400 mx-auto mb-4" />
                  <h3 className="text-lg font-semibold mb-2">No Recipes Configured</h3>
                  <p className="text-gray-600 dark:text-gray-400 mb-4">
                    Create CMP recipes to standardize planarization processes
                  </p>
                  <Button>
                    <Plus className="w-4 h-4 mr-2" />
                    Create Recipe
                  </Button>
                </div>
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
    </div>
  )
}
