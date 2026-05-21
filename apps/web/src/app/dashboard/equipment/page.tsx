'use client'

/**
 * Equipment Dashboard — Fab Tool Communications
 *
 * Operator-facing view of the SECS/GEM equipment infrastructure landed
 * in PRs #33-#36 + #43 (HTTP exposure). Three things on one screen:
 *
 *   1. Equipment list — every fab tool registered with the platform.
 *      Click through for events + alarm history.
 *
 *   2. Active alarms panel — every alarm currently firing across the
 *      caller's equipment, newest first. The "what's broken right now"
 *      view; this is the screen the fab-floor operator keeps open.
 *
 *   3. Quick stats — totals for the bar at the top.
 *
 * Tenant isolation is enforced server-side via Postgres RLS — the
 * caller sees only their org's equipment + events + alarms.
 */

import { useMemo } from 'react'
import Link from 'next/link'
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
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Factory,
  Power,
  Siren,
} from 'lucide-react'

import { processControlAPI, getErrorMessage } from '@/lib/api-client'

// Severity → color tier (SEMI E30 conventions).
function severityColor(s: number): string {
  if (s >= 5) return 'bg-red-500'
  if (s >= 4) return 'bg-orange-500'
  if (s >= 3) return 'bg-yellow-500'
  if (s >= 2) return 'bg-blue-500'
  return 'bg-gray-500'
}

function severityLabel(s: number): string {
  if (s >= 5) return 'critical'
  if (s >= 4) return 'major'
  if (s >= 3) return 'minor'
  if (s >= 2) return 'warning'
  return 'info'
}

function formatRelativeTime(iso: string | null): string {
  if (!iso) return '—'
  const then = new Date(iso).getTime()
  if (isNaN(then)) return iso
  const ms = Date.now() - then
  const s = Math.floor(ms / 1000)
  if (s < 60) return `${s}s ago`
  const m = Math.floor(s / 60)
  if (m < 60) return `${m}m ago`
  const h = Math.floor(m / 60)
  if (h < 24) return `${h}h ago`
  return `${Math.floor(h / 24)}d ago`
}

export default function EquipmentDashboardPage() {
  const equipmentQuery = useQuery({
    queryKey: ['equipment', 'list'],
    queryFn: () => processControlAPI.equipment.list(),
  })

  const alarmsQuery = useQuery({
    queryKey: ['equipment', 'active-alarms'],
    queryFn: () => processControlAPI.equipment.activeAlarms(50),
    refetchInterval: 10_000, // poll every 10s; alarms move fast
  })

  // Map equipment_id → name for the alarms table.
  const equipmentNameById = useMemo(() => {
    const m = new Map<string, string>()
    for (const e of equipmentQuery.data ?? []) m.set(e.id, e.name)
    return m
  }, [equipmentQuery.data])

  const totalEquipment = equipmentQuery.data?.length ?? 0
  const enabledCount = equipmentQuery.data?.filter((e) => e.enabled).length ?? 0
  const activeAlarmCount = alarmsQuery.data?.length ?? 0

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight flex items-center gap-2">
          <Factory className="w-6 h-6" /> Equipment
        </h1>
        <p className="text-gray-400 text-sm mt-1">
          Fab tools connected over SECS/HSMS. Events and alarms are
          collected automatically by the Equipment Manager service —
          this dashboard shows what&apos;s live and what&apos;s firing.
        </p>
      </div>

      {/* Stats */}
      <div className="grid gap-4 md:grid-cols-3">
        <Card>
          <CardContent className="pt-6 flex items-center gap-3">
            <Cpu className="w-8 h-8 text-gray-400" />
            <div>
              <div className="text-2xl font-bold">{totalEquipment}</div>
              <p className="text-xs text-gray-400">
                Equipment registered
                {totalEquipment > 0 && ` • ${enabledCount} enabled`}
              </p>
            </div>
          </CardContent>
        </Card>
        <Card>
          <CardContent className="pt-6 flex items-center gap-3">
            <Power className="w-8 h-8 text-emerald-500" />
            <div>
              <div className="text-2xl font-bold">{enabledCount}</div>
              <p className="text-xs text-gray-400">Active connections</p>
            </div>
          </CardContent>
        </Card>
        <Card>
          <CardContent className="pt-6 flex items-center gap-3">
            <Siren
              className={`w-8 h-8 ${activeAlarmCount > 0 ? 'text-red-500' : 'text-gray-400'}`}
            />
            <div>
              <div className="text-2xl font-bold">{activeAlarmCount}</div>
              <p className="text-xs text-gray-400">
                Active alarms{activeAlarmCount > 0 && ' — needs attention'}
              </p>
            </div>
          </CardContent>
        </Card>
      </div>

      {/* Errors */}
      {equipmentQuery.isError && (
        <Alert variant="destructive">
          <AlertTriangle className="w-4 h-4" />
          <AlertDescription>
            Equipment fetch failed: {getErrorMessage(equipmentQuery.error)}
          </AlertDescription>
        </Alert>
      )}
      {alarmsQuery.isError && (
        <Alert variant="destructive">
          <AlertTriangle className="w-4 h-4" />
          <AlertDescription>
            Alarms fetch failed: {getErrorMessage(alarmsQuery.error)}
          </AlertDescription>
        </Alert>
      )}

      {/* Active alarms — pinned to top because it's the actionable thing */}
      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2">
            <Siren className="w-5 h-5" /> Active alarms
            {activeAlarmCount > 0 && (
              <Badge variant="destructive">{activeAlarmCount}</Badge>
            )}
          </CardTitle>
          <CardDescription>
            Currently-firing alarms across all your equipment. Auto-refreshes
            every 10 seconds.
          </CardDescription>
        </CardHeader>
        <CardContent>
          {alarmsQuery.isLoading && (
            <p className="text-gray-400 text-sm py-4">Loading…</p>
          )}
          {!alarmsQuery.isLoading && activeAlarmCount === 0 && (
            <div className="flex items-center gap-2 text-emerald-500 py-4">
              <CheckCircle2 className="w-5 h-5" />
              <span>No active alarms — all clear.</span>
            </div>
          )}
          {activeAlarmCount > 0 && (
            <div className="overflow-x-auto">
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead>Severity</TableHead>
                    <TableHead>ALID</TableHead>
                    <TableHead>Equipment</TableHead>
                    <TableHead>Description</TableHead>
                    <TableHead className="text-right">Fired</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {(alarmsQuery.data ?? []).map((a) => (
                    <TableRow key={a.id}>
                      <TableCell>
                        <Badge
                          className={`${severityColor(a.severity)} text-white font-mono`}
                        >
                          {a.severity} · {severityLabel(a.severity)}
                        </Badge>
                      </TableCell>
                      <TableCell className="font-mono">{a.alid}</TableCell>
                      <TableCell>
                        <Link
                          href={`/dashboard/equipment/${a.equipment_id}`}
                          className="text-blue-400 hover:text-blue-300 underline-offset-2 hover:underline"
                        >
                          {equipmentNameById.get(a.equipment_id) || a.equipment_id.slice(0, 8)}
                        </Link>
                      </TableCell>
                      <TableCell className="text-gray-300">{a.altx || '—'}</TableCell>
                      <TableCell className="text-right text-gray-400 text-xs whitespace-nowrap">
                        {formatRelativeTime(a.fired_at)}
                      </TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            </div>
          )}
        </CardContent>
      </Card>

      {/* Equipment list */}
      <Card>
        <CardHeader>
          <CardTitle>Registered equipment</CardTitle>
          <CardDescription>
            {equipmentQuery.isLoading
              ? 'Loading…'
              : totalEquipment === 0
                ? 'No equipment configured. Add rows to the `equipment` table to register a tool.'
                : `${totalEquipment} fab tool${totalEquipment === 1 ? '' : 's'}`}
          </CardDescription>
        </CardHeader>
        <CardContent>
          {totalEquipment > 0 && (
            <div className="overflow-x-auto">
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead>Name</TableHead>
                    <TableHead>Kind</TableHead>
                    <TableHead>HSMS</TableHead>
                    <TableHead>Role</TableHead>
                    <TableHead>Status</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {(equipmentQuery.data ?? []).map((e) => (
                    <TableRow key={e.id} className="hover:bg-gray-800/30">
                      <TableCell>
                        <Link
                          href={`/dashboard/equipment/${e.id}`}
                          className="text-blue-400 hover:text-blue-300 underline-offset-2 hover:underline"
                        >
                          {e.name}
                        </Link>
                      </TableCell>
                      <TableCell className="text-gray-300">{e.kind}</TableCell>
                      <TableCell className="font-mono text-sm">
                        {e.hsms_host}:{e.hsms_port}
                      </TableCell>
                      <TableCell>
                        <Badge variant="outline">{e.hsms_role}</Badge>
                      </TableCell>
                      <TableCell>
                        {e.enabled ? (
                          <Badge className="bg-emerald-600">enabled</Badge>
                        ) : (
                          <Badge variant="outline" className="text-gray-400">
                            disabled
                          </Badge>
                        )}
                      </TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            </div>
          )}
        </CardContent>
      </Card>
    </div>
  )
}
