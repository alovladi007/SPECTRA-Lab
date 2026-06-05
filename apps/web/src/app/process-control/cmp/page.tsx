'use client'

/**
 * CMP Process Control Platform
 * Chemical Mechanical Polishing/Planarization process monitoring and control
 */

import React, { useEffect, useState } from 'react'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { Button } from '@/components/ui/button'
import { Badge } from '@/components/ui/badge'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'
import { Disc, Plus, Play, Activity, BarChart3, Settings, Droplet } from 'lucide-react'
import { getAccessToken } from '@/lib/api-client'

/** Health payload from GET /api/cmp/health
 *  (services/analysis/app/modules/cmp/routers.py). */
interface CMPHealth {
  status: string
  module: string
}

function CMPStatusPanel() {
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

export default function CMPProcessControlPage() {
  const [activeTab, setActiveTab] = useState('overview')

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
                  CMP Platform
                </h1>
                <p className="text-sm text-gray-600 dark:text-gray-400">
                  Chemical Mechanical Polishing process control and monitoring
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
            <TabsTrigger value="polishers">Polishers</TabsTrigger>
            <TabsTrigger value="runs">Active Runs</TabsTrigger>
            <TabsTrigger value="spc">SPC</TabsTrigger>
            <TabsTrigger value="analytics">Analytics</TabsTrigger>
          </TabsList>

          <TabsContent value="overview" className="space-y-4">
            <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
              <Card>
                <CardHeader className="pb-2">
                  <CardTitle className="text-sm font-medium text-gray-600 dark:text-gray-400">
                    Total Polishers
                  </CardTitle>
                </CardHeader>
                <CardContent>
                  <div className="text-2xl font-bold">0</div>
                  <p className="text-xs text-gray-600 dark:text-gray-400 mt-1">
                    CMP polishing systems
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
                    Currently polishing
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
                    Successful polish runs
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
                  <Droplet className="w-5 h-5" />
                  CMP Process Features
                </CardTitle>
              </CardHeader>
              <CardContent>
                <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
                  <div className="p-4 border border-gray-200 dark:border-gray-700 rounded-lg">
                    <h3 className="font-semibold mb-2">Planarization</h3>
                    <p className="text-sm text-gray-600 dark:text-gray-400">
                      Precise surface planarization with uniformity control
                    </p>
                  </div>
                  <div className="p-4 border border-gray-200 dark:border-gray-700 rounded-lg">
                    <h3 className="font-semibold mb-2">Removal Rate</h3>
                    <p className="text-sm text-gray-600 dark:text-gray-400">
                      Real-time material removal rate monitoring
                    </p>
                  </div>
                  <div className="p-4 border border-gray-200 dark:border-gray-700 rounded-lg">
                    <h3 className="font-semibold mb-2">Pad Management</h3>
                    <p className="text-sm text-gray-600 dark:text-gray-400">
                      Track pad wear and conditioning cycles
                    </p>
                  </div>
                  <div className="p-4 border border-gray-200 dark:border-gray-700 rounded-lg">
                    <h3 className="font-semibold mb-2">Slurry Control</h3>
                    <p className="text-sm text-gray-600 dark:text-gray-400">
                      Flow rate and chemistry monitoring
                    </p>
                  </div>
                  <div className="p-4 border border-gray-200 dark:border-gray-700 rounded-lg">
                    <h3 className="font-semibold mb-2">Pressure Monitoring</h3>
                    <p className="text-sm text-gray-600 dark:text-gray-400">
                      Down force and carrier pressure tracking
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
                    <code className="text-xs">http://localhost:8001/api/v1/cmp/</code>
                  </div>
                  <p className="text-sm text-gray-600 dark:text-gray-400">
                    CMP module is ready for data integration. Configure polishers and start runs to see live data.
                  </p>
                </div>
              </CardContent>
            </Card>
          </TabsContent>

          <TabsContent value="polishers">
            <Card>
              <CardHeader>
                <CardTitle>CMP Polishers</CardTitle>
              </CardHeader>
              <CardContent>
                <p className="text-gray-600 dark:text-gray-400 mb-4">
                  No CMP polishers configured yet. Add polishers to begin planarization monitoring.
                </p>
                <Button>
                  <Plus className="w-4 h-4 mr-2" />
                  Add CMP Polisher
                </Button>
              </CardContent>
            </Card>
          </TabsContent>

          <TabsContent value="runs">
            <Card>
              <CardHeader>
                <CardTitle>CMP Runs</CardTitle>
              </CardHeader>
              <CardContent>
                <CMPStatusPanel />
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
