'use client'

/**
 * PVD Process Control Platform
 * Physical Vapor Deposition process monitoring and control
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
import { Layers, Plus, Play, Activity, BarChart3, Settings, Zap } from 'lucide-react'
import { getAccessToken } from '@/lib/api-client'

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

function PVDRunsTable() {
  const [runs, setRuns] = useState<RunListItem[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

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
  }, [])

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
      <p className="text-sm text-gray-600 dark:text-gray-400 py-6">
        No PVD runs yet — runs appear here once ingested.
      </p>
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

export default function PVDProcessControlPage() {
  const [activeTab, setActiveTab] = useState('overview')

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
                  PVD Platform
                </h1>
                <p className="text-sm text-gray-600 dark:text-gray-400">
                  Physical Vapor Deposition process control and monitoring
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
        <Tabs value={activeTab} onValueChange={setActiveTab} className="space-y-4">
          <TabsList>
            <TabsTrigger value="overview">Overview</TabsTrigger>
            <TabsTrigger value="tools">Tools</TabsTrigger>
            <TabsTrigger value="runs">Active Runs</TabsTrigger>
            <TabsTrigger value="spc">SPC</TabsTrigger>
            <TabsTrigger value="analytics">Analytics</TabsTrigger>
          </TabsList>

          <TabsContent value="overview" className="space-y-4">
            <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
              <Card>
                <CardHeader className="pb-2">
                  <CardTitle className="text-sm font-medium text-gray-600 dark:text-gray-400">
                    Total Tools
                  </CardTitle>
                </CardHeader>
                <CardContent>
                  <div className="text-2xl font-bold">0</div>
                  <p className="text-xs text-gray-600 dark:text-gray-400 mt-1">
                    PVD deposition systems
                  </p>
                </CardContent>
              </Card>

              <Card>
                <CardHeader className="pb-2">
                  <CardTitle className="text-sm font-medium text-gray-600 dark:text-gray-400">
                    Active Runs
                  </CardTitle>
                </CardHeader>
                <CardContent>
                  <div className="text-2xl font-bold">0</div>
                  <p className="text-xs text-gray-600 dark:text-gray-400 mt-1">
                    Currently processing
                  </p>
                </CardContent>
              </Card>

              <Card>
                <CardHeader className="pb-2">
                  <CardTitle className="text-sm font-medium text-gray-600 dark:text-gray-400">
                    Completed Today
                  </CardTitle>
                </CardHeader>
                <CardContent>
                  <div className="text-2xl font-bold">0</div>
                  <p className="text-xs text-gray-600 dark:text-gray-400 mt-1">
                    Successful depositions
                  </p>
                </CardContent>
              </Card>

              <Card>
                <CardHeader className="pb-2">
                  <CardTitle className="text-sm font-medium text-gray-600 dark:text-gray-400">
                    System Health
                  </CardTitle>
                </CardHeader>
                <CardContent>
                  <div className="flex items-center gap-2">
                    <Badge variant="secondary">Ready</Badge>
                  </div>
                  <p className="text-xs text-gray-600 dark:text-gray-400 mt-1">
                    All systems nominal
                  </p>
                </CardContent>
              </Card>
            </div>

            <Card>
              <CardHeader>
                <CardTitle className="flex items-center gap-2">
                  <Zap className="w-5 h-5" />
                  PVD Process Features
                </CardTitle>
              </CardHeader>
              <CardContent>
                <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
                  <div className="p-4 border border-gray-200 dark:border-gray-700 rounded-lg">
                    <h3 className="font-semibold mb-2">Film Deposition</h3>
                    <p className="text-sm text-gray-600 dark:text-gray-400">
                      Precise thin film deposition control with real-time monitoring
                    </p>
                  </div>
                  <div className="p-4 border border-gray-200 dark:border-gray-700 rounded-lg">
                    <h3 className="font-semibold mb-2">Thickness Control</h3>
                    <p className="text-sm text-gray-600 dark:text-gray-400">
                      Advanced thickness uniformity and rate monitoring
                    </p>
                  </div>
                  <div className="p-4 border border-gray-200 dark:border-gray-700 rounded-lg">
                    <h3 className="font-semibold mb-2">Target Management</h3>
                    <p className="text-sm text-gray-600 dark:text-gray-400">
                      Track target lifetime and replacement scheduling
                    </p>
                  </div>
                  <div className="p-4 border border-gray-200 dark:border-gray-700 rounded-lg">
                    <h3 className="font-semibold mb-2">Power Control</h3>
                    <p className="text-sm text-gray-600 dark:text-gray-400">
                      RF/DC power monitoring and control
                    </p>
                  </div>
                  <div className="p-4 border border-gray-200 dark:border-gray-700 rounded-lg">
                    <h3 className="font-semibold mb-2">Pressure Monitoring</h3>
                    <p className="text-sm text-gray-600 dark:text-gray-400">
                      Base and process pressure tracking
                    </p>
                  </div>
                  <div className="p-4 border border-gray-200 dark:border-gray-700 rounded-lg">
                    <h3 className="font-semibold mb-2">SPC Integration</h3>
                    <p className="text-sm text-gray-600 dark:text-gray-400">
                      Real-time statistical process control
                    </p>
                  </div>
                </div>
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <CardTitle>API Integration</CardTitle>
              </CardHeader>
              <CardContent>
                <div className="space-y-2">
                  <div className="flex items-center justify-between p-3 bg-gray-50 dark:bg-gray-800 rounded-lg">
                    <span className="text-sm font-medium">Backend API</span>
                    <Badge variant="secondary">Connected</Badge>
                  </div>
                  <div className="flex items-center justify-between p-3 bg-gray-50 dark:bg-gray-800 rounded-lg">
                    <span className="text-sm font-medium">Endpoint</span>
                    <code className="text-xs">http://localhost:8001/api/v1/pvd/</code>
                  </div>
                  <p className="text-sm text-gray-600 dark:text-gray-400">
                    PVD module is ready for data integration. Configure tools and start runs to see live data.
                  </p>
                </div>
              </CardContent>
            </Card>
          </TabsContent>

          <TabsContent value="tools">
            <Card>
              <CardHeader>
                <CardTitle>PVD Tools</CardTitle>
              </CardHeader>
              <CardContent>
                <p className="text-gray-600 dark:text-gray-400 mb-4">
                  No PVD tools configured yet. Add tools to begin deposition monitoring.
                </p>
                <Button>
                  <Plus className="w-4 h-4 mr-2" />
                  Add PVD Tool
                </Button>
              </CardContent>
            </Card>
          </TabsContent>

          <TabsContent value="runs">
            <Card>
              <CardHeader>
                <CardTitle>PVD Runs</CardTitle>
              </CardHeader>
              <CardContent>
                <PVDRunsTable />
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
                  SPC charts will appear here once runs are completed and data is available.
                </p>
              </CardContent>
            </Card>
          </TabsContent>

          <TabsContent value="analytics">
            <Card>
              <CardHeader>
                <CardTitle>Process Analytics</CardTitle>
              </CardHeader>
              <CardContent>
                <p className="text-gray-600 dark:text-gray-400">
                  Analytics and insights will be available after collecting process data.
                </p>
              </CardContent>
            </Card>
          </TabsContent>
        </Tabs>
      </div>
    </div>
  )
}
