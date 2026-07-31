'use client'

/**
 * Dashboard home — the platform's landing surface.
 *
 * Following the audit closeout (PRs #37–#43), every backend capability
 * has a UI. This page is the front door, so its job is now twofold:
 *
 *   1. Show what the platform actually *does right now* — real numbers
 *      from real APIs, not hardcoded marketing values.
 *   2. Give one click into every major capability area, including the
 *      newly-landed Equipment (SECS/HSMS) and STDF surfaces.
 *
 * Live data sources:
 *   - GET /api/v1/equipment              → registered tools
 *   - GET /api/v1/equipment/active-alarms → fab-floor "what's broken now"
 *   - GET /api/v1/stdf/imports           → STDF imports + most-recent yield
 *
 * Falls back to "—" if a backend is offline; never blocks rendering.
 */

import React, { useMemo } from 'react'
import Link from 'next/link'
import { useQuery } from '@tanstack/react-query'
import {
  Zap, Waves, Layers, Beaker, TrendingUp, Brain,
  Activity, BarChart3, CheckCircle2, Clock, AlertTriangle,
  ArrowRight, Sparkles, Target, Gauge, TrendingDown, ClipboardCheck,
  Factory, FileText, Siren, Cpu,
} from 'lucide-react'

import { processControlAPI, authHeader } from '@/lib/api-client'
import { useSystemHealth } from '@/lib/useSystemHealth'

// ---------------------------------------------------------------------------
// Live-data shapes (STDF API has no api-client surface yet; fetch directly).
// ---------------------------------------------------------------------------

interface STDFImportSummary {
  id: string
  filename: string
  lot_id: string | null
  total_dut: number
  passed: number
  failed: number
  yield_pct: number
  created_at: string | null
}

interface STDFListResponse {
  items: STDFImportSummary[]
  total: number
  limit: number
  offset: number
}

async function fetchSTDFRecent(): Promise<STDFListResponse> {
  const res = await fetch('/api/v1/stdf/imports?limit=5&offset=0', {
    headers: authHeader(),
  })
  if (!res.ok) throw new Error(`STDF history HTTP ${res.status}`)
  return (await res.json()) as STDFListResponse
}

// ---------------------------------------------------------------------------
// Static — these don't (yet) have live backends.
// ---------------------------------------------------------------------------

const categories = [
  {
    name: 'Electrical',
    icon: Zap,
    color: 'from-yellow-500 to-orange-500',
    methods: 10,
    description: '4PP, Hall Effect, I-V, C-V, BJT, MOSFET, Solar Cell, DLTS, EBIC, PCD',
    href: '/dashboard/electrical/four-point-probe',
  },
  {
    name: 'Optical',
    icon: Waves,
    color: 'from-blue-500 to-cyan-500',
    methods: 5,
    description: 'UV-Vis-NIR, FTIR, Ellipsometry, Photoluminescence, Raman',
    href: '/dashboard/optical/uv-vis-nir',
  },
  {
    name: 'Structural',
    icon: Layers,
    color: 'from-purple-500 to-pink-500',
    methods: 5,
    description: 'XRD, SEM, TEM, AFM, Optical Microscopy',
    href: '/dashboard/structural/xrd',
  },
  {
    name: 'Chemical',
    icon: Beaker,
    color: 'from-green-500 to-emerald-500',
    methods: 6,
    description: 'XPS, XRF (Surface) • SIMS, RBS, NAA, Etch (Bulk)',
    href: '/dashboard/chemical/surface-analysis',
  },
  {
    name: 'Equipment',
    icon: Factory,
    color: 'from-amber-500 to-yellow-500',
    methods: 5,
    description: 'SECS-II / HSMS fab tools, event collection, alarm tracking — wired end-to-end',
    href: '/dashboard/equipment',
    badge: 'LIVE',
  },
  {
    name: 'STDF',
    icon: FileText,
    color: 'from-rose-500 to-pink-500',
    methods: 3,
    description: 'STDF V4 import, parametric Cpk, wafer maps, yield + drift trends',
    href: '/dashboard/stdf',
    badge: 'LIVE',
  },
  {
    name: 'SPC',
    icon: TrendingUp,
    color: 'from-red-500 to-rose-500',
    methods: 4,
    description: 'X-bar/R, I-MR, EWMA, CUSUM charts with Western Electric rules',
    href: '/dashboard/spc',
  },
  {
    name: 'ML / Virtual Metrology',
    icon: Brain,
    color: 'from-indigo-500 to-purple-500',
    methods: 6,
    description: 'AutoML, VM models, drift monitoring, explainability, A/B testing',
    href: '/dashboard/ml/vm-models',
  },
  {
    name: 'LIMS / ELN',
    icon: ClipboardCheck,
    color: 'from-teal-500 to-cyan-500',
    methods: 7,
    description: 'Samples, chain of custody, lab notebook, e-sigs, SOPs, reports, FAIR',
    href: '/dashboard/lims/samples',
  },
  {
    name: 'Process Simulation',
    icon: Activity,
    color: 'from-violet-500 to-purple-500',
    methods: 6,
    description: 'Diffusion, oxidation, SPC, calibration, batch jobs, predictive maintenance',
    href: '/dashboard/simulation/diffusion',
  },
  {
    name: 'Process Control',
    icon: Gauge,
    color: 'from-amber-500 to-orange-500',
    methods: 7,
    description: 'Ion implant, RTP, CVD, PVD, CMP, SPC, virtual metrology',
    href: '/process-control/ion-implant',
  },
  {
    name: 'CVD Platform',
    icon: Layers,
    color: 'from-sky-500 to-blue-500',
    methods: 4,
    description: 'PECVD, LPCVD, MOCVD, AACVD — real-time monitoring with SPC',
    href: '/cvd/workspace',
  },
]

const quickLinks = [
  { name: 'Equipment Floor', href: '/dashboard/equipment', icon: Factory },
  { name: 'Import STDF', href: '/dashboard/stdf', icon: FileText },
  { name: 'Instruments', href: '/system/instruments', icon: Cpu },
  { name: 'Sample Manager', href: '/samples', icon: BarChart3 },
  { name: 'System Settings', href: '/system/settings', icon: Gauge },
]

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

function severityColor(s: number): string {
  if (s >= 5) return 'bg-red-500'
  if (s >= 4) return 'bg-orange-500'
  if (s >= 3) return 'bg-yellow-500'
  if (s >= 2) return 'bg-blue-500'
  return 'bg-gray-500'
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

// Type for the merged activity feed entries — alarms + STDF imports stitched
// together by occurred time.
type ActivityEntry =
  | {
      kind: 'alarm'
      id: string
      title: string
      sample: string
      time: string
      iso: string | null
      severity: number
      href: string
    }
  | {
      kind: 'stdf'
      id: string
      title: string
      sample: string
      time: string
      iso: string | null
      href: string
    }

// ---------------------------------------------------------------------------
// Page
// ---------------------------------------------------------------------------

export default function DashboardPage() {
  // Equipment / alarms / STDF — all best-effort; failures fall back to "—".
  const equipmentQuery = useQuery({
    queryKey: ['equipment', 'list'],
    queryFn: () => processControlAPI.equipment.list(),
    retry: false,
    refetchInterval: 30_000,
  })

  const alarmsQuery = useQuery({
    queryKey: ['equipment', 'active-alarms'],
    queryFn: () => processControlAPI.equipment.activeAlarms(10),
    retry: false,
    refetchInterval: 10_000,
  })

  const stdfQuery = useQuery({
    queryKey: ['stdf', 'recent'],
    queryFn: fetchSTDFRecent,
    retry: false,
    refetchInterval: 30_000,
  })

  const equipmentNameById = useMemo(() => {
    const m = new Map<string, string>()
    for (const e of equipmentQuery.data ?? []) m.set(e.id, e.name)
    return m
  }, [equipmentQuery.data])

  const health = useSystemHealth()
  const totalEquipment = equipmentQuery.data?.length
  const enabledCount = equipmentQuery.data?.filter((e) => e.enabled).length ?? 0
  const activeAlarmCount = alarmsQuery.data?.length
  const stdfTotal = stdfQuery.data?.total
  const lastYield = stdfQuery.data?.items?.[0]?.yield_pct

  // Merge active alarms + recent STDF imports into one feed, newest-first.
  const activity: ActivityEntry[] = useMemo(() => {
    const items: ActivityEntry[] = []
    for (const a of alarmsQuery.data ?? []) {
      items.push({
        kind: 'alarm',
        id: a.id,
        title: `Alarm fired: ${a.altx || `ALID ${a.alid}`}`,
        sample: equipmentNameById.get(a.equipment_id) || a.equipment_id.slice(0, 8),
        time: formatRelativeTime(a.fired_at),
        iso: a.fired_at,
        severity: a.severity,
        href: `/dashboard/equipment/${a.equipment_id}`,
      })
    }
    for (const s of stdfQuery.data?.items ?? []) {
      items.push({
        kind: 'stdf',
        id: s.id,
        title: `STDF import • ${s.yield_pct.toFixed(1)}% yield (${s.passed}/${s.total_dut})`,
        sample: s.lot_id || s.filename,
        time: formatRelativeTime(s.created_at),
        iso: s.created_at,
        href: `/dashboard/stdf/history/${s.id}`,
      })
    }
    items.sort((a, b) => {
      const ta = a.iso ? new Date(a.iso).getTime() : 0
      const tb = b.iso ? new Date(b.iso).getTime() : 0
      return tb - ta
    })
    return items.slice(0, 6)
  }, [alarmsQuery.data, stdfQuery.data, equipmentNameById])

  return (
    <div className="space-y-6">
      {/* Header */}
      <div>
        <h1 className="text-3xl font-bold text-gray-900">Dashboard</h1>
        <p className="text-gray-600 mt-1">
          Enterprise Semiconductor Characterization Platform · all 16 sessions ✓ · backend↔frontend wired end-to-end
        </p>
      </div>

      {/* Stats Grid — every card is now live data. */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
        <StatCard
          name="Equipment registered"
          value={totalEquipment === undefined ? '—' : String(totalEquipment)}
          sub={
            totalEquipment === undefined
              ? equipmentQuery.isLoading ? 'Loading…' : 'Backend offline'
              : totalEquipment === 0
                ? 'No tools registered yet'
                : `${enabledCount} enabled`
          }
          trend="neutral"
          icon={Cpu}
        />
        <StatCard
          name="Active alarms"
          value={activeAlarmCount === undefined ? '—' : String(activeAlarmCount)}
          sub={
            activeAlarmCount === undefined
              ? alarmsQuery.isLoading ? 'Loading…' : 'Backend offline'
              : activeAlarmCount === 0
                ? 'All clear ✓'
                : 'Needs attention'
          }
          trend={activeAlarmCount && activeAlarmCount > 0 ? 'down' : 'neutral'}
          icon={Siren}
          accent={activeAlarmCount && activeAlarmCount > 0 ? 'danger' : 'default'}
        />
        <StatCard
          name="STDF imports"
          value={stdfTotal === undefined ? '—' : String(stdfTotal)}
          sub={
            stdfTotal === undefined
              ? stdfQuery.isLoading ? 'Loading…' : 'Backend offline'
              : stdfTotal === 0
                ? 'Upload a file to get started'
                : 'On record'
          }
          trend="up"
          icon={FileText}
        />
        <StatCard
          name="Last yield"
          value={lastYield === undefined ? '—' : `${lastYield.toFixed(1)}%`}
          sub={lastYield === undefined ? 'No imports yet' : 'Most recent STDF'}
          trend={lastYield !== undefined && lastYield >= 90 ? 'up' : 'down'}
          icon={Target}
        />
      </div>

      {/* Platform Capabilities */}
      <div>
        <div className="flex items-center justify-between mb-4">
          <h2 className="text-lg font-bold text-gray-900">Platform Capabilities</h2>
          <span className="text-sm text-gray-600">
            {categories.length} surfaces · 60+ methods
          </span>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
          {categories.map((category) => (
            <Link
              key={category.name}
              href={category.href}
              className="group bg-white rounded-lg shadow-sm border border-gray-200 p-6 hover:shadow-lg transition-all duration-200 hover:border-blue-300"
            >
              <div className="flex items-start gap-4">
                <div className={`w-12 h-12 bg-gradient-to-br ${category.color} rounded-xl flex items-center justify-center flex-shrink-0`}>
                  <category.icon className="w-6 h-6 text-white" />
                </div>
                <div className="flex-1 min-w-0">
                  <div className="flex items-center justify-between gap-2">
                    <h3 className="text-lg font-semibold text-gray-900">{category.name}</h3>
                    <div className="flex items-center gap-2 flex-shrink-0">
                      {'badge' in category && category.badge && (
                        <span className="px-2 py-0.5 text-xs bg-emerald-100 text-emerald-700 rounded-full font-medium">
                          {category.badge}
                        </span>
                      )}
                      <span className="text-sm font-medium text-gray-500">
                        {category.methods}
                      </span>
                    </div>
                  </div>
                  <p className="text-sm text-gray-600 mt-2 line-clamp-2">{category.description}</p>
                  <div className="flex items-center gap-2 mt-4 text-blue-600 group-hover:text-blue-700">
                    <span className="text-sm font-medium">Explore</span>
                    <ArrowRight className="w-4 h-4 group-hover:translate-x-1 transition-transform" />
                  </div>
                </div>
              </div>
            </Link>
          ))}
        </div>
      </div>

      {/* Recent Activity & Quick Links */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Recent Activity — live, merged feed */}
        <div className="lg:col-span-2 bg-white rounded-lg shadow-sm border border-gray-200">
          <div className="px-6 py-4 border-b border-gray-200 flex items-center justify-between">
            <h2 className="text-lg font-semibold text-gray-900">Recent Activity</h2>
            <span className="text-xs text-gray-500">
              Alarms · STDF imports · refreshes every 10s
            </span>
          </div>
          <div className="divide-y divide-gray-200">
            {activity.length === 0 ? (
              <div className="px-6 py-10 text-center text-sm text-gray-500">
                {alarmsQuery.isLoading || stdfQuery.isLoading
                  ? 'Loading recent activity…'
                  : 'No activity yet. Register equipment or import an STDF file to populate this feed.'}
              </div>
            ) : (
              activity.map((entry) => (
                <Link
                  key={`${entry.kind}-${entry.id}`}
                  href={entry.href}
                  className="block px-6 py-4 hover:bg-gray-50"
                >
                  <div className="flex items-center gap-4">
                    <div
                      className={`w-2 h-2 rounded-full ${
                        entry.kind === 'alarm'
                          ? severityColor(entry.severity)
                          : 'bg-blue-500'
                      } ${entry.kind === 'alarm' && entry.severity >= 4 ? 'animate-pulse' : ''}`}
                    />
                    <div className="flex-1 min-w-0">
                      <p className="text-sm font-medium text-gray-900 truncate">
                        {entry.title}
                      </p>
                      <p className="text-sm text-gray-600 mt-1 truncate">{entry.sample}</p>
                    </div>
                    <div className="flex items-center gap-2 text-sm text-gray-500 flex-shrink-0">
                      <Clock className="w-4 h-4" />
                      {entry.time}
                    </div>
                  </div>
                </Link>
              ))
            )}
          </div>
          <div className="px-6 py-3 border-t border-gray-200 flex items-center justify-between text-sm">
            <Link
              href="/dashboard/equipment"
              className="text-blue-600 hover:text-blue-700 font-medium"
            >
              All alarms →
            </Link>
            <Link
              href="/dashboard/stdf/history"
              className="text-blue-600 hover:text-blue-700 font-medium"
            >
              All STDF imports →
            </Link>
          </div>
        </div>

        {/* Quick Actions */}
        <div className="bg-white rounded-lg shadow-sm border border-gray-200">
          <div className="px-6 py-4 border-b border-gray-200">
            <h2 className="text-lg font-semibold text-gray-900">Quick Actions</h2>
          </div>
          <div className="p-6 space-y-3">
            {quickLinks.map((link) => (
              <Link
                key={link.name}
                href={link.href}
                className="flex items-center gap-3 p-3 rounded-lg hover:bg-gray-50 transition-colors group"
              >
                <div className="w-10 h-10 bg-blue-50 rounded-lg flex items-center justify-center group-hover:bg-blue-100 transition-colors">
                  <link.icon className="w-5 h-5 text-blue-600" />
                </div>
                <span className="text-sm font-medium text-gray-900 group-hover:text-blue-600 transition-colors">
                  {link.name}
                </span>
              </Link>
            ))}
          </div>
        </div>
      </div>

      {/* Platform Status */}
      <div className="bg-gradient-to-br from-blue-500 to-purple-600 rounded-lg shadow-lg p-6 text-white">
        <div className="flex items-center justify-between">
          <div>
            <h3 className="text-xl font-bold">Platform Status</h3>
            <p className="text-blue-100 mt-1">
              {health.loading
                ? 'Checking backend services…'
                : health.allHealthy
                  ? `All ${health.total} backend services operational`
                  : `${health.healthyCount} of ${health.total} backend services healthy`}
            </p>
          </div>
          {health.allHealthy ? (
            <CheckCircle2 className="w-12 h-12 text-white/80" />
          ) : (
            <AlertTriangle className="w-12 h-12 text-amber-200" />
          )}
        </div>
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mt-6">
          <StatusTile
            label="Services healthy"
            value={health.loading ? '—' : `${health.healthyCount} / ${health.total}`}
            highlight={!health.loading && !health.allHealthy ? 'danger' : undefined}
          />
          <StatusTile
            label="Equipment"
            value={totalEquipment === undefined ? '—' : `${totalEquipment} tool${totalEquipment === 1 ? '' : 's'}`}
          />
          <StatusTile
            label="Active alarms"
            value={activeAlarmCount === undefined ? '—' : String(activeAlarmCount)}
            highlight={activeAlarmCount && activeAlarmCount > 0 ? 'danger' : undefined}
          />
          <StatusTile
            label="STDF imports"
            value={stdfTotal === undefined ? '—' : String(stdfTotal)}
          />
        </div>
      </div>
    </div>
  )
}

// ---------------------------------------------------------------------------
// Subcomponents
// ---------------------------------------------------------------------------

function StatCard({
  name,
  value,
  sub,
  trend,
  icon: Icon,
  accent = 'default',
}: {
  name: string
  value: string
  sub: string
  trend: 'up' | 'down' | 'neutral'
  icon: React.ComponentType<{ className?: string }>
  accent?: 'default' | 'danger'
}) {
  const iconBg =
    accent === 'danger'
      ? 'bg-gradient-to-br from-red-500 to-orange-500'
      : 'bg-gradient-to-br from-blue-500 to-purple-600'

  const subColor =
    trend === 'up'
      ? 'text-green-600'
      : trend === 'down'
        ? 'text-red-600'
        : 'text-gray-600'

  return (
    <div className="bg-white rounded-lg shadow-sm border border-gray-200 p-6">
      <div className="flex items-center justify-between">
        <div className="flex-1 min-w-0">
          <p className="text-sm font-medium text-gray-600 truncate">{name}</p>
          <p className="text-3xl font-bold text-gray-900 mt-2">{value}</p>
          <p className={`text-sm mt-2 flex items-center gap-1 ${subColor}`}>
            {trend === 'up' && <TrendingUp className="w-4 h-4" />}
            {trend === 'down' && <TrendingDown className="w-4 h-4" />}
            <span className="truncate">{sub}</span>
          </p>
        </div>
        <div className={`w-12 h-12 ${iconBg} rounded-xl flex items-center justify-center flex-shrink-0`}>
          <Icon className="w-6 h-6 text-white" />
        </div>
      </div>
    </div>
  )
}

function StatusTile({
  label,
  value,
  highlight,
}: {
  label: string
  value: string
  highlight?: 'danger'
}) {
  return (
    <div className="bg-white/10 rounded-lg p-4 backdrop-blur-sm">
      <p className="text-sm text-blue-100">{label}</p>
      <p className={`text-2xl font-bold mt-1 ${highlight === 'danger' ? 'text-red-200' : ''}`}>
        {value}
      </p>
    </div>
  )
}
