'use client'

/**
 * Equipment Detail — one tool's full event + alarm history.
 *
 * Backed by:
 *   GET /api/v1/equipment/{id}
 *   GET /api/v1/equipment/{id}/events?limit=100
 *   GET /api/v1/equipment/{id}/alarms      (active + cleared, newest first)
 */

import { useMemo } from 'react'
import Link from 'next/link'
import { useParams } from 'next/navigation'
import { useQuery } from '@tanstack/react-query'
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from '@/components/ui/card'
import { Badge } from '@/components/ui/badge'
import { Alert, AlertDescription } from '@/components/ui/alert'
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from '@/components/ui/table'
import {
  ArrowLeft,
  AlertTriangle,
  CheckCircle2,
  Siren,
} from 'lucide-react'

import { processControlAPI, getErrorMessage } from '@/lib/api-client'

function severityColor(s: number): string {
  if (s >= 5) return 'bg-red-500'
  if (s >= 4) return 'bg-orange-500'
  if (s >= 3) return 'bg-yellow-500'
  if (s >= 2) return 'bg-blue-500'
  return 'bg-gray-500'
}

function formatTimestamp(iso: string | null): string {
  if (!iso) return '—'
  const d = new Date(iso)
  if (isNaN(d.getTime())) return iso
  return d.toLocaleString()
}

function formatReports(reports: Array<{ rptid: number; values: unknown[] }>): string {
  if (!reports || reports.length === 0) return '—'
  return reports
    .map((r) => `RPT ${r.rptid}: [${r.values.map((v) => JSON.stringify(v)).join(', ')}]`)
    .join(' • ')
}

export default function EquipmentDetailPage() {
  const params = useParams<{ id: string }>()
  const equipmentId = params?.id

  const equipmentQuery = useQuery({
    queryKey: ['equipment', equipmentId],
    queryFn: () => processControlAPI.equipment.get(equipmentId!),
    enabled: !!equipmentId,
  })

  const eventsQuery = useQuery({
    queryKey: ['equipment', equipmentId, 'events'],
    queryFn: () => processControlAPI.equipment.events(equipmentId!, { limit: 100 }),
    enabled: !!equipmentId,
    refetchInterval: 15_000,
  })

  const alarmsQuery = useQuery({
    queryKey: ['equipment', equipmentId, 'alarms'],
    queryFn: () => processControlAPI.equipment.alarms(equipmentId!, { limit: 100 }),
    enabled: !!equipmentId,
    refetchInterval: 10_000,
  })

  const activeAlarmCount = useMemo(
    () => (alarmsQuery.data ?? []).filter((a) => a.is_active).length,
    [alarmsQuery.data],
  )

  if (equipmentQuery.isError) {
    return (
      <Alert variant="destructive">
        <AlertTriangle className="w-4 h-4" />
        <AlertDescription>
          {getErrorMessage(equipmentQuery.error)}
        </AlertDescription>
      </Alert>
    )
  }

  const eq = equipmentQuery.data

  return (
    <div className="space-y-6">
      <div>
        <Link
          href="/dashboard/equipment"
          className="text-blue-400 hover:text-blue-300 inline-flex items-center gap-1 text-sm"
        >
          <ArrowLeft className="w-4 h-4" /> back to equipment
        </Link>
      </div>

      {equipmentQuery.isLoading && <p className="text-gray-400">Loading…</p>}

      {eq && (
        <>
          <div>
            <h1 className="text-2xl font-bold tracking-tight">{eq.name}</h1>
            <p className="text-gray-400 text-sm mt-1">
              <span className="font-mono">{eq.kind}</span> •{' '}
              <span className="font-mono">{eq.hsms_host}:{eq.hsms_port}</span> •{' '}
              role <span className="font-mono">{eq.hsms_role}</span>
            </p>
            <div className="flex gap-2 mt-3">
              {eq.enabled ? (
                <Badge className="bg-emerald-600">enabled</Badge>
              ) : (
                <Badge variant="outline" className="text-gray-400">
                  disabled
                </Badge>
              )}
              {activeAlarmCount > 0 && (
                <Badge variant="destructive">
                  <Siren className="w-3 h-3 mr-1" /> {activeAlarmCount} active alarm
                  {activeAlarmCount === 1 ? '' : 's'}
                </Badge>
              )}
            </div>
            {eq.description && (
              <p className="text-sm text-gray-300 mt-3">{eq.description}</p>
            )}
          </div>

          {/* Alarms */}
          <Card>
            <CardHeader>
              <CardTitle>Alarm history</CardTitle>
              <CardDescription>
                {alarmsQuery.isLoading
                  ? 'Loading…'
                  : `${alarmsQuery.data?.length ?? 0} alarm${alarmsQuery.data?.length === 1 ? '' : 's'} on record`}
              </CardDescription>
            </CardHeader>
            <CardContent>
              {!alarmsQuery.isLoading && (alarmsQuery.data?.length ?? 0) === 0 && (
                <div className="flex items-center gap-2 text-emerald-500 py-4">
                  <CheckCircle2 className="w-5 h-5" />
                  <span>No alarms ever fired on this equipment.</span>
                </div>
              )}
              {(alarmsQuery.data?.length ?? 0) > 0 && (
                <div className="overflow-x-auto">
                  <Table>
                    <TableHeader>
                      <TableRow>
                        <TableHead>Status</TableHead>
                        <TableHead>Severity</TableHead>
                        <TableHead>ALID</TableHead>
                        <TableHead>Description</TableHead>
                        <TableHead>Fired</TableHead>
                        <TableHead>Cleared</TableHead>
                      </TableRow>
                    </TableHeader>
                    <TableBody>
                      {(alarmsQuery.data ?? []).map((a) => (
                        <TableRow key={a.id}>
                          <TableCell>
                            {a.is_active ? (
                              <Badge variant="destructive">ACTIVE</Badge>
                            ) : (
                              <Badge variant="outline" className="text-gray-400">
                                cleared
                              </Badge>
                            )}
                          </TableCell>
                          <TableCell>
                            <Badge
                              className={`${severityColor(a.severity)} text-white font-mono`}
                            >
                              {a.severity}
                            </Badge>
                          </TableCell>
                          <TableCell className="font-mono">{a.alid}</TableCell>
                          <TableCell>{a.altx || '—'}</TableCell>
                          <TableCell className="text-gray-400 text-xs whitespace-nowrap">
                            {formatTimestamp(a.fired_at)}
                          </TableCell>
                          <TableCell className="text-gray-400 text-xs whitespace-nowrap">
                            {a.cleared_at ? formatTimestamp(a.cleared_at) : '—'}
                          </TableCell>
                        </TableRow>
                      ))}
                    </TableBody>
                  </Table>
                </div>
              )}
            </CardContent>
          </Card>

          {/* Events */}
          <Card>
            <CardHeader>
              <CardTitle>Recent collection events</CardTitle>
              <CardDescription>
                {eventsQuery.isLoading
                  ? 'Loading…'
                  : `${eventsQuery.data?.length ?? 0} of the most recent S6F11 firings`}
              </CardDescription>
            </CardHeader>
            <CardContent>
              {!eventsQuery.isLoading && (eventsQuery.data?.length ?? 0) === 0 && (
                <p className="text-sm text-gray-400 py-4">
                  No events received yet. The Equipment Manager service writes
                  to this table when the tool sends S6F11 messages.
                </p>
              )}
              {(eventsQuery.data?.length ?? 0) > 0 && (
                <div className="overflow-x-auto">
                  <Table>
                    <TableHeader>
                      <TableRow>
                        <TableHead>When</TableHead>
                        <TableHead>CEID</TableHead>
                        <TableHead>DATAID</TableHead>
                        <TableHead>Reports</TableHead>
                      </TableRow>
                    </TableHeader>
                    <TableBody>
                      {(eventsQuery.data ?? []).map((ev) => (
                        <TableRow key={ev.id}>
                          <TableCell className="text-gray-400 text-xs whitespace-nowrap">
                            {formatTimestamp(ev.occurred_at)}
                          </TableCell>
                          <TableCell className="font-mono">{ev.ceid}</TableCell>
                          <TableCell className="font-mono text-gray-400">
                            {ev.dataid}
                          </TableCell>
                          <TableCell className="text-sm text-gray-300 font-mono">
                            {formatReports(ev.reports)}
                          </TableCell>
                        </TableRow>
                      ))}
                    </TableBody>
                  </Table>
                </div>
              )}
            </CardContent>
          </Card>
        </>
      )}
    </div>
  )
}
