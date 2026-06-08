/**
 * Batch Job Manager - Manufacturing Execution System
 *
 * Live view of the process_control orchestrator job queue. These are REAL
 * orchestrator jobs (ion-implant / RTP / simulation / calibration), populated
 * by actual run submissions. The store is per-process and ephemeral, so an idle
 * orchestrator legitimately returns an empty list — that is the truth, not a bug.
 */

"use client"

import React from 'react'
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from '@/components/ui/card'
import { Badge } from '@/components/ui/badge'
import { Separator } from '@/components/ui/separator'
import { Button } from '@/components/ui/button'
import { Progress } from '@/components/ui/progress'
import { Play, Clock, CheckCircle2, XCircle, Loader2 } from 'lucide-react'
import { RoleDisplay } from '@/components/shared/RBACActionButtons'
import { jobsAPI, getErrorMessage, type ProcessJob } from '@/lib/api-client'

const STATUS_VARIANT: Record<string, 'default' | 'secondary' | 'destructive' | 'outline'> = {
  running: 'default',
  queued: 'secondary',
  retrying: 'secondary',
  completed: 'outline',
  failed: 'destructive',
  cancelled: 'outline',
}

function prettifyType(jobType: string): string {
  switch (jobType) {
    case 'ion_implant':
      return 'Ion Implant'
    case 'rtp':
      return 'RTP'
    case 'simulation':
      return 'Simulation'
    case 'calibration':
      return 'Calibration'
    default:
      return jobType
  }
}

function formatDate(value: string | null): string {
  if (!value) return '—'
  const d = new Date(value)
  if (Number.isNaN(d.getTime())) return value
  return d.toLocaleString()
}

const CANCELLABLE = new Set(['queued', 'running'])

export const BatchJobMES: React.FC = () => {
  const queryClient = useQueryClient()

  const {
    data,
    isLoading,
    isError,
    error,
  } = useQuery({
    queryKey: ['process', 'jobs'],
    queryFn: () => jobsAPI.list({ page_size: 100 }),
    refetchInterval: 5000,
  })

  const cancelMutation = useMutation({
    mutationFn: (jobId: string) => jobsAPI.cancel(jobId),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['process', 'jobs'] })
    },
  })

  const jobs: ProcessJob[] = data?.jobs ?? []

  // All counts derived strictly from the real fetched array.
  const runningCount = jobs.filter((j) => j.status === 'running').length
  const queuedCount = jobs.filter((j) => j.status === 'queued' || j.status === 'retrying').length
  const completedCount = jobs.filter((j) => j.status === 'completed').length
  const failedCount = jobs.filter((j) => j.status === 'failed').length

  return (
    <div className="p-6 space-y-6">
      {/* Header */}
      <div className="flex justify-between items-start">
        <div>
          <h1 className="text-3xl font-bold">Batch Job Manager</h1>
          <p className="text-muted-foreground mt-1">
            Live view of jobs in the process-control orchestrator queue
          </p>
        </div>
        <div className="flex flex-col items-end gap-2">
          <RoleDisplay showPermissions={false} />
          <Badge variant="outline" className="text-xs">Orchestrator: Celery + Redis</Badge>
        </div>
      </div>

      <Separator />

      {/* Status Cards — every value is derived from the fetched jobs array */}
      <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
        <Card>
          <CardHeader className="pb-3">
            <CardTitle className="text-sm font-medium flex items-center gap-2">
              <Play className="w-4 h-4 text-blue-500" />
              Running
            </CardTitle>
          </CardHeader>
          <CardContent>
            <div className="text-2xl font-bold">{isLoading ? '—' : runningCount}</div>
            <p className="text-xs text-muted-foreground">Active jobs</p>
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="pb-3">
            <CardTitle className="text-sm font-medium flex items-center gap-2">
              <Clock className="w-4 h-4 text-yellow-500" />
              Queued
            </CardTitle>
          </CardHeader>
          <CardContent>
            <div className="text-2xl font-bold">{isLoading ? '—' : queuedCount}</div>
            <p className="text-xs text-muted-foreground">Waiting / retrying</p>
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="pb-3">
            <CardTitle className="text-sm font-medium flex items-center gap-2">
              <CheckCircle2 className="w-4 h-4 text-green-500" />
              Completed
            </CardTitle>
          </CardHeader>
          <CardContent>
            <div className="text-2xl font-bold">{isLoading ? '—' : completedCount}</div>
            <p className="text-xs text-muted-foreground">Finished in this queue</p>
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="pb-3">
            <CardTitle className="text-sm font-medium flex items-center gap-2">
              <XCircle className="w-4 h-4 text-red-500" />
              Failed
            </CardTitle>
          </CardHeader>
          <CardContent>
            <div className="text-2xl font-bold">{isLoading ? '—' : failedCount}</div>
            <p className="text-xs text-muted-foreground">Errored jobs</p>
          </CardContent>
        </Card>
      </div>

      {/* Jobs table */}
      <Card>
        <CardHeader>
          <CardTitle>Orchestrator Jobs</CardTitle>
          <CardDescription>
            Real jobs from the process-control orchestrator. Polled every 5s.
          </CardDescription>
        </CardHeader>
        <CardContent>
          {cancelMutation.isError && (
            <div className="mb-4 rounded-md border border-destructive/50 bg-destructive/10 p-3 text-sm text-destructive">
              {getErrorMessage(cancelMutation.error)}
            </div>
          )}

          {isLoading ? (
            <div className="flex items-center gap-2 py-8 text-sm text-muted-foreground">
              <Loader2 className="w-4 h-4 animate-spin" />
              Loading jobs…
            </div>
          ) : isError ? (
            <div className="rounded-md border border-destructive/50 bg-destructive/10 p-4 text-sm text-destructive">
              Failed to load jobs: {getErrorMessage(error)}
            </div>
          ) : jobs.length === 0 ? (
            <div className="py-10 text-center">
              <p className="text-sm font-medium">No jobs in the orchestrator queue.</p>
              <p className="mt-1 text-xs text-muted-foreground">
                Jobs appear here when ion-implant or RTP runs are submitted. The orchestrator&apos;s
                job store is per-process and ephemeral, so an idle queue is expected.
              </p>
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-sm">
                <thead>
                  <tr className="border-b text-left text-xs text-muted-foreground">
                    <th className="py-2 pr-4 font-medium">Job ID</th>
                    <th className="py-2 pr-4 font-medium">Type</th>
                    <th className="py-2 pr-4 font-medium">Status</th>
                    <th className="py-2 pr-4 font-medium">Progress</th>
                    <th className="py-2 pr-4 font-medium">Step</th>
                    <th className="py-2 pr-4 font-medium">Created</th>
                    <th className="py-2 pr-0 font-medium text-right">Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {jobs.map((job) => {
                    const cancellable = CANCELLABLE.has(job.status)
                    const isCancellingThis =
                      cancelMutation.isPending && cancelMutation.variables === job.job_id
                    return (
                      <tr key={job.job_id} className="border-b last:border-0 align-top">
                        <td className="py-3 pr-4 font-mono text-xs" title={job.job_id}>
                          {job.job_id.length > 12 ? `${job.job_id.slice(0, 12)}…` : job.job_id}
                        </td>
                        <td className="py-3 pr-4">{prettifyType(job.job_type)}</td>
                        <td className="py-3 pr-4">
                          <Badge variant={STATUS_VARIANT[job.status] ?? 'outline'}>
                            {job.status}
                          </Badge>
                        </td>
                        <td className="py-3 pr-4 w-40">
                          <div className="flex items-center gap-2">
                            <Progress value={job.progress ?? 0} className="w-24" />
                            <span className="text-xs text-muted-foreground">
                              {job.progress ?? 0}%
                            </span>
                          </div>
                        </td>
                        <td className="py-3 pr-4 text-muted-foreground">
                          {job.current_step || '—'}
                        </td>
                        <td className="py-3 pr-4 text-muted-foreground whitespace-nowrap">
                          {formatDate(job.created_at)}
                        </td>
                        <td className="py-3 pr-0 text-right">
                          {cancellable ? (
                            <Button
                              size="sm"
                              variant="destructive"
                              disabled={isCancellingThis}
                              onClick={() => cancelMutation.mutate(job.job_id)}
                            >
                              {isCancellingThis ? (
                                <Loader2 className="w-4 h-4 animate-spin" />
                              ) : (
                                'Cancel'
                              )}
                            </Button>
                          ) : (
                            <span className="text-xs text-muted-foreground">—</span>
                          )}
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          )}
        </CardContent>
      </Card>
    </div>
  )
}

export default BatchJobMES
