'use client'

import { useEffect, useState } from 'react'

/**
 * Polls the three backend services' /health endpoints (proxied under /healthz/*
 * in next.config.js) and reports REAL aggregate status. Replaces the previously
 * hardcoded "All systems operational" string so the indicator reflects reality.
 */

export interface ServiceHealth {
  key: string
  label: string
  healthy: boolean
}

export interface SystemHealth {
  /** True only when every service responded healthy. */
  allHealthy: boolean
  healthyCount: number
  total: number
  services: ServiceHealth[]
  loading: boolean
}

const SERVICES: Array<{ key: string; label: string; path: string }> = [
  { key: 'analysis', label: 'Analysis', path: '/healthz/analysis' },
  { key: 'lims', label: 'LIMS', path: '/healthz/lims' },
  { key: 'process-control', label: 'Process Control', path: '/healthz/process-control' },
]

async function probe(path: string): Promise<boolean> {
  try {
    const res = await fetch(path, { cache: 'no-store' })
    if (!res.ok) return false
    const body = await res.json().catch(() => null)
    // Each backend returns {"status":"healthy",...}; treat a 200 without that
    // field as healthy too (the endpoint answered).
    return !body || body.status === undefined || body.status === 'healthy'
  } catch {
    return false
  }
}

/**
 * @param intervalMs poll cadence (default 30s). Pass 0 to probe once.
 */
export function useSystemHealth(intervalMs = 30_000): SystemHealth {
  const [services, setServices] = useState<ServiceHealth[]>(
    SERVICES.map((s) => ({ key: s.key, label: s.label, healthy: false })),
  )
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    let cancelled = false

    async function check() {
      const results = await Promise.all(
        SERVICES.map(async (s) => ({
          key: s.key,
          label: s.label,
          healthy: await probe(s.path),
        })),
      )
      if (!cancelled) {
        setServices(results)
        setLoading(false)
      }
    }

    check()
    if (intervalMs > 0) {
      const id = setInterval(check, intervalMs)
      return () => {
        cancelled = true
        clearInterval(id)
      }
    }
    return () => {
      cancelled = true
    }
  }, [intervalMs])

  const healthyCount = services.filter((s) => s.healthy).length
  return {
    services,
    healthyCount,
    total: services.length,
    allHealthy: healthyCount === services.length,
    loading,
  }
}
