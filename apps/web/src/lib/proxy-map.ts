/**
 * Runtime API proxy map (Definition-of-DONE fix).
 *
 * next.config.js rewrites are serialized into the standalone bundle at BUILD
 * time, so the ANALYSIS_INTERNAL_URL / LIMS_INTERNAL_URL / PC_INTERNAL_URL
 * env vars were silently ignored by the production image — the compose boot
 * check caught the containerized web dialing localhost:8002 from inside its
 * own container. The App-Router route handlers under src/app/api and
 * src/app/healthz call resolveProxy() at REQUEST time, so the same image
 * works in dev, compose, and k8s purely via env.
 *
 * This table mirrors next.config.js's rewrites exactly (route handlers take
 * filesystem precedence over afterFiles rewrites, so in `next dev` these
 * handlers serve the same mapping the rewrites used to).
 */

type Service = 'analysis' | 'lims' | 'pc'

export function serviceBase(service: Service): string {
  switch (service) {
    case 'analysis':
      return process.env.ANALYSIS_INTERNAL_URL || 'http://localhost:8001'
    case 'lims':
      return process.env.LIMS_INTERNAL_URL || 'http://localhost:8002'
    case 'pc':
      return process.env.PC_INTERNAL_URL || 'http://localhost:8003'
  }
}

/** Prefixes forwarded verbatim (path unchanged) per service. */
const VERBATIM: Array<[Service, string[]]> = [
  [
    'analysis',
    [
      '/api/v1/cvd/', '/api/v1/diffusion/', '/api/v1/oxidation/', '/api/v1/calibration/',
      '/api/v1/optical/', '/api/v1/structural/', '/api/v1/predictive-maintenance/',
      '/api/v1/electrical/', '/api/v1/stdf/', '/api/v1/client-errors',
      '/api/pvd/', '/api/cmp/', '/api/v1/runs', '/api/v1/results',
      '/api/v1/calibrations/', '/api/v1/fair/', '/api/v1/automl/', '/api/v1/ab-testing/',
      '/api/v1/explainability/', '/api/v1/monitoring/', '/api/sims/', '/api/rbs/',
      '/api/naa/', '/api/etch/', '/api/xps/', '/api/xrf/', '/api/simulator/',
      '/api/v1/analysis-spc/', '/api/v1/research/',
    ],
  ],
  [
    'pc',
    [
      '/api/ion/', '/api/rtp/', '/api/jobs', '/api/v1/instruments/', '/api/v1/equipment/',
      '/api/v1/safety/', '/api/v1/implant/', '/api/v1/rtp/', '/api/v1/spc/', '/api/v1/vm/',
    ],
  ],
]

/** LIMS collection roots that must map straight to the backend's canonical
 *  slash path (the backend 307s the slashless form with an absolute
 *  cross-origin Location the browser can't follow). */
const LIMS_COLLECTIONS = ['samples', 'sops', 'eln', 'users', 'signatures', 'custody']

/**
 * Resolve an incoming pathname to {service, destPath}, or null when the path
 * is not proxied (lets Next fall through to its own 404).
 */
export function resolveProxy(pathname: string): { service: Service; destPath: string } | null {
  if (pathname.startsWith('/healthz/')) {
    const svc = pathname.slice('/healthz/'.length)
    if (svc === 'analysis') return { service: 'analysis', destPath: '/health' }
    if (svc === 'lims') return { service: 'lims', destPath: '/health' }
    if (svc === 'process-control') return { service: 'pc', destPath: '/health' }
    return null
  }

  // LIMS path-remap: /api/v1/lims/<rest> → /api/<rest> (collection roots get
  // the canonical trailing slash).
  if (pathname === '/api/v1/lims' || pathname.startsWith('/api/v1/lims/')) {
    const rest = pathname.slice('/api/v1/lims'.length) // '' or '/…'
    for (const c of LIMS_COLLECTIONS) {
      if (rest === `/${c}`) return { service: 'lims', destPath: `/api/${c}/` }
    }
    return { service: 'lims', destPath: `/api${rest}` }
  }

  for (const [service, prefixes] of VERBATIM) {
    for (const prefix of prefixes) {
      if (pathname === prefix || pathname.startsWith(prefix) || pathname === prefix.replace(/\/$/, '')) {
        // '/api/v1/runs' and '/api/v1/results' need the canonical trailing
        // slash on the exact collection root (same 307 problem as LIMS).
        if (
          service === 'analysis' &&
          (pathname === '/api/v1/runs' || pathname === '/api/v1/results')
        ) {
          return { service, destPath: `${pathname}/` }
        }
        return { service, destPath: pathname }
      }
    }
  }
  return null
}
