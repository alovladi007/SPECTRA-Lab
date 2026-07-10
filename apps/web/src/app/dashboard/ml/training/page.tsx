'use client'

import { useState, useEffect } from 'react'
import Link from 'next/link'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Button } from '@/components/ui/button'
import { Badge } from '@/components/ui/badge'
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from '@/components/ui/table'
import { Loader2, Cpu, Clock, ListChecks, AlertCircle } from 'lucide-react'
import { getAccessToken } from '@/lib/api-client'

// Proxy-relative: routes through the Next rewrite (/api/v1/* → backend)
// instead of hitting the backend directly and tripping CORS.
const API_BASE_URL = '/api/v1'

interface TrainingJob {
  job_id: string
  status: string
  [key: string]: unknown
}

interface AlgorithmCatalog {
  regression?: string[]
  classification?: string[]
}

interface Preset {
  name?: string
  description?: string
  max_time_minutes?: number
  algorithms?: string[]
}

// Map a job status string onto one of the Badge variants.
function statusVariant(
  status: string
): 'default' | 'success' | 'destructive' | 'secondary' | 'warning' | 'outline' {
  const s = (status || '').toLowerCase()
  if (s === 'completed' || s === 'succeeded' || s === 'success') return 'success'
  if (s === 'failed' || s === 'error') return 'destructive'
  if (s === 'running' || s === 'in_progress') return 'secondary'
  if (s === 'pending' || s === 'queued') return 'warning'
  return 'outline'
}

// Render an arbitrary job field value defensively (job shape may vary).
function renderValue(value: unknown): string {
  if (value === null || value === undefined) return '-'
  if (typeof value === 'object') {
    try {
      return JSON.stringify(value)
    } catch {
      return String(value)
    }
  }
  return String(value)
}

export default function TrainingPage() {
  const [jobs, setJobs] = useState<TrainingJob[]>([])
  const [algorithms, setAlgorithms] = useState<AlgorithmCatalog>({})
  const [presets, setPresets] = useState<Record<string, Preset>>({})
  const [isLoading, setIsLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    let cancelled = false

    async function loadAll() {
      setIsLoading(true)
      setError(null)
      try {
        const authHeaders = { Authorization: `Bearer ${getAccessToken()}` }
        const [jobsRes, algosRes, presetsRes] = await Promise.all([
          fetch(`${API_BASE_URL}/automl/jobs`, { headers: authHeaders }),
          fetch(`${API_BASE_URL}/automl/algorithms`, { headers: authHeaders }),
          fetch(`${API_BASE_URL}/automl/presets`, { headers: authHeaders }),
        ])

        if (!jobsRes.ok) throw new Error(`Failed to load jobs (HTTP ${jobsRes.status})`)
        if (!algosRes.ok) throw new Error(`Failed to load algorithms (HTTP ${algosRes.status})`)
        if (!presetsRes.ok) throw new Error(`Failed to load presets (HTTP ${presetsRes.status})`)

        const jobsData = await jobsRes.json()
        const algosData = await algosRes.json()
        const presetsData = await presetsRes.json()

        if (cancelled) return

        setJobs(Array.isArray(jobsData?.jobs) ? jobsData.jobs : [])
        setAlgorithms(algosData?.algorithms ?? {})
        setPresets(presetsData?.presets ?? {})
      } catch (err) {
        if (cancelled) return
        setError(err instanceof Error ? err.message : 'Failed to load training data')
      } finally {
        if (!cancelled) setIsLoading(false)
      }
    }

    loadAll()
    return () => {
      cancelled = true
    }
  }, [])

  // Columns shown in the jobs table: job_id + status first, then any other
  // fields present on the returned jobs (rendered generically).
  const extraColumns = Array.from(
    new Set(
      jobs.flatMap((job) =>
        Object.keys(job ?? {}).filter((k) => k !== 'job_id' && k !== 'status')
      )
    )
  )

  const regression = algorithms?.regression ?? []
  const classification = algorithms?.classification ?? []
  const presetEntries = Object.entries(presets ?? {})

  return (
    <div className="space-y-6">
      {/* Header */}
      <div>
        <h1 className="text-3xl font-bold tracking-tight">Model Training</h1>
        <p className="text-muted-foreground mt-2">
          Live view of AutoML training jobs, the supported algorithm catalog, and
          tuning presets.
        </p>
      </div>

      {/* Loading state */}
      {isLoading && (
        <div className="flex items-center justify-center py-16 text-muted-foreground">
          <Loader2 className="h-6 w-6 animate-spin mr-3" />
          <span>Loading training data…</span>
        </div>
      )}

      {/* Error state */}
      {!isLoading && error && (
        <Card>
          <CardContent className="flex items-start gap-3 py-6">
            <AlertCircle className="h-5 w-5 text-red-600 mt-0.5 shrink-0" />
            <div>
              <div className="font-semibold text-red-700 mb-1">
                Could not load training data
              </div>
              <div className="text-sm text-muted-foreground">{error}</div>
            </div>
          </CardContent>
        </Card>
      )}

      {!isLoading && !error && (
        <>
          {/* Training jobs */}
          <Card>
            <CardHeader>
              <CardTitle className="flex items-center gap-2">
                <Clock className="h-5 w-5" />
                Training Jobs
              </CardTitle>
              <CardDescription>
                {jobs.length} job{jobs.length === 1 ? '' : 's'} from the AutoML pipeline
              </CardDescription>
            </CardHeader>
            <CardContent>
              {jobs.length === 0 ? (
                <div className="flex flex-col items-center justify-center py-12 text-center">
                  <Clock className="h-12 w-12 text-muted-foreground mb-4" />
                  <h3 className="text-lg font-semibold mb-1">No training jobs yet</h3>
                  <p className="text-muted-foreground max-w-md mb-4">
                    No training jobs yet — start one from the AutoML page.
                  </p>
                  <Link href="/dashboard/ml/automl">
                    <Button>Go to AutoML</Button>
                  </Link>
                </div>
              ) : (
                <Table>
                  <TableHeader>
                    <TableRow>
                      <TableHead>Job ID</TableHead>
                      <TableHead>Status</TableHead>
                      {extraColumns.map((col) => (
                        <TableHead key={col}>{col}</TableHead>
                      ))}
                    </TableRow>
                  </TableHeader>
                  <TableBody>
                    {jobs.map((job, idx) => (
                      <TableRow key={job?.job_id ?? idx}>
                        <TableCell className="font-mono text-xs">
                          {renderValue(job?.job_id)}
                        </TableCell>
                        <TableCell>
                          <Badge variant={statusVariant(job?.status)}>
                            {renderValue(job?.status)}
                          </Badge>
                        </TableCell>
                        {extraColumns.map((col) => (
                          <TableCell key={col} className="text-sm">
                            {renderValue(job?.[col])}
                          </TableCell>
                        ))}
                      </TableRow>
                    ))}
                  </TableBody>
                </Table>
              )}
            </CardContent>
          </Card>

          {/* Algorithm catalog */}
          <Card>
            <CardHeader>
              <CardTitle className="flex items-center gap-2">
                <Cpu className="h-5 w-5" />
                Algorithm Catalog
              </CardTitle>
              <CardDescription>
                Algorithms supported by the AutoML platform
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-6">
              <div>
                <h3 className="text-sm font-semibold mb-2">
                  Regression{' '}
                  <span className="text-muted-foreground font-normal">
                    ({regression.length})
                  </span>
                </h3>
                {regression.length === 0 ? (
                  <p className="text-sm text-muted-foreground">
                    No regression algorithms reported.
                  </p>
                ) : (
                  <div className="flex flex-wrap gap-2">
                    {regression.map((algo) => (
                      <Badge key={algo} variant="secondary">
                        {algo}
                      </Badge>
                    ))}
                  </div>
                )}
              </div>

              <div>
                <h3 className="text-sm font-semibold mb-2">
                  Classification{' '}
                  <span className="text-muted-foreground font-normal">
                    ({classification.length})
                  </span>
                </h3>
                {classification.length === 0 ? (
                  <p className="text-sm text-muted-foreground">
                    No classification algorithms reported.
                  </p>
                ) : (
                  <div className="flex flex-wrap gap-2">
                    {classification.map((algo) => (
                      <Badge key={algo} variant="outline">
                        {algo}
                      </Badge>
                    ))}
                  </div>
                )}
              </div>
            </CardContent>
          </Card>

          {/* Presets */}
          <Card>
            <CardHeader>
              <CardTitle className="flex items-center gap-2">
                <ListChecks className="h-5 w-5" />
                Training Presets
              </CardTitle>
              <CardDescription>
                Predefined AutoML configurations and time budgets
              </CardDescription>
            </CardHeader>
            <CardContent>
              {presetEntries.length === 0 ? (
                <p className="text-sm text-muted-foreground">
                  No presets available.
                </p>
              ) : (
                <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
                  {presetEntries.map(([key, preset]) => (
                    <div
                      key={key}
                      className="rounded-lg border p-4 flex flex-col h-full"
                    >
                      <div className="font-semibold mb-1">
                        {preset?.name ?? key}
                      </div>
                      <p className="text-sm text-muted-foreground flex-1">
                        {preset?.description ?? 'No description provided.'}
                      </p>
                      <div className="mt-3 flex items-center gap-2 flex-wrap">
                        {typeof preset?.max_time_minutes === 'number' && (
                          <Badge variant="default">
                            <Clock className="h-3 w-3 mr-1" />
                            {preset.max_time_minutes} min
                          </Badge>
                        )}
                        {(preset?.algorithms?.length ?? 0) > 0 && (
                          <Badge variant="outline">
                            {preset!.algorithms!.length} algorithms
                          </Badge>
                        )}
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </CardContent>
          </Card>
        </>
      )}
    </div>
  )
}
