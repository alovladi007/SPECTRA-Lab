// Internal service URLs for the rewrite proxy. In dev these default to the
// local uvicorn ports; in compose/k8s the SAME image works by setting
// ANALYSIS_INTERNAL_URL / LIMS_INTERNAL_URL / PC_INTERNAL_URL (standalone
// output runs rewrites in production too).
const ANALYSIS = process.env.ANALYSIS_INTERNAL_URL || 'http://localhost:8001'
const LIMS = process.env.LIMS_INTERNAL_URL || 'http://localhost:8002'
const PC = process.env.PC_INTERNAL_URL || 'http://localhost:8003'

/** @type {import('next').NextConfig} */
const nextConfig = {
  reactStrictMode: true,
  output: 'standalone',
  async rewrites() {
    return [
      // Per-service health probes for the live "system status" indicator in the
      // sidebar + dashboard. Each backend exposes an unauthenticated /health at
      // its root; expose them under /healthz/* so the browser can poll real
      // status instead of a hardcoded "All systems operational" string.
      {
        source: '/healthz/analysis',
        destination: `${ANALYSIS}/health`,
      },
      {
        source: '/healthz/lims',
        destination: `${LIMS}/health`,
      },
      {
        source: '/healthz/process-control',
        destination: `${PC}/health`,
      },
      // Analysis Service (Port 8001) - CVD, Diffusion, Oxidation, Calibration, Predictive Maintenance
      {
        source: '/api/v1/cvd/:path*',
        destination: `${ANALYSIS}/api/v1/cvd/:path*`,
      },
      {
        source: '/api/v1/diffusion/:path*',
        destination: `${ANALYSIS}/api/v1/diffusion/:path*`,
      },
      {
        source: '/api/v1/oxidation/:path*',
        destination: `${ANALYSIS}/api/v1/oxidation/:path*`,
      },
      {
        source: '/api/v1/calibration/:path*',
        destination: `${ANALYSIS}/api/v1/calibration/:path*`,
      },
      {
        source: '/api/v1/optical/:path*',
        destination: `${ANALYSIS}/api/v1/optical/:path*`,
      },
      {
        source: '/api/v1/structural/:path*',
        destination: `${ANALYSIS}/api/v1/structural/:path*`,
      },
      {
        source: '/api/v1/predictive-maintenance/:path*',
        destination: `${ANALYSIS}/api/v1/predictive-maintenance/:path*`,
      },
      {
        source: '/api/v1/electrical/:path*',
        destination: `${ANALYSIS}/api/v1/electrical/:path*`,
      },
      {
        source: '/api/v1/stdf/:path*',
        destination: `${ANALYSIS}/api/v1/stdf/:path*`,
      },
      // Client-error sink lives on analysis (port 8001). ErrorLogger and
      // ErrorBoundary POST here from the browser; without this rewrite
      // the call hits localhost:8001 cross-origin and trips CORS.
      {
        source: '/api/v1/client-errors',
        destination: `${ANALYSIS}/api/v1/client-errors`,
      },
      // PVD / CMP / Runs / Calibrations (plural) → Analysis (8001). The
      // frontend dashboards under /process-control/pvd, /process-control/cmp,
      // /experiments → /runs, and the calibrations-listing page all call
      // these prefixes; the analysis service serves them but the rewrites
      // were missing, so every page would 404 at the dev proxy.
      // PVD/CMP analytics routers mount at bare /api/pvd and /api/cmp (NOT
      // /api/v1/...) on the analysis service. Tables provisioned by migration
      // 0015.
      {
        source: '/api/pvd/:path*',
        destination: `${ANALYSIS}/api/pvd/:path*`,
      },
      {
        source: '/api/cmp/:path*',
        destination: `${ANALYSIS}/api/cmp/:path*`,
      },
      // Runs collection root: slashless → backend's canonical slash path, so the
      // @router.get("/") 307-to-absolute-cross-origin redirect never fires
      // (same reasoning as the LIMS collection roots). Must precede the generic
      // runs rule below.
      {
        source: '/api/v1/runs',
        destination: `${ANALYSIS}/api/v1/runs/`,
      },
      {
        source: '/api/v1/runs/:path*',
        destination: `${ANALYSIS}/api/v1/runs/:path*`,
      },
      // Results collection root + items (same slashless-root treatment as runs).
      {
        source: '/api/v1/results',
        destination: `${ANALYSIS}/api/v1/results/`,
      },
      {
        source: '/api/v1/results/:path*',
        destination: `${ANALYSIS}/api/v1/results/:path*`,
      },
      {
        source: '/api/v1/calibrations/:path*',
        destination: `${ANALYSIS}/api/v1/calibrations/:path*`,
      },
      {
        source: '/api/v1/fair/:path*',
        destination: `${ANALYSIS}/api/v1/fair/:path*`,
      },
      // ML surfaces → Analysis (8001). The /dashboard/ml/* pages (automl,
      // ab-testing, explainability, monitoring) used to fetch
      // http://localhost:8001 directly, which trips CORS from the browser.
      // These rewrites let them use proxy-relative /api/v1/* paths instead.
      {
        source: '/api/v1/automl/:path*',
        destination: `${ANALYSIS}/api/v1/automl/:path*`,
      },
      {
        source: '/api/v1/ab-testing/:path*',
        destination: `${ANALYSIS}/api/v1/ab-testing/:path*`,
      },
      {
        source: '/api/v1/explainability/:path*',
        destination: `${ANALYSIS}/api/v1/explainability/:path*`,
      },
      {
        source: '/api/v1/monitoring/:path*',
        destination: `${ANALYSIS}/api/v1/monitoring/:path*`,
      },
      // Chemical analysis methods → Analysis (8001). These routes live at bare
      // /api/* (no /v1/) on the chemical sub-routers grafted into the analysis
      // app. The bulk-analysis + surface-analysis pages call them directly.
      {
        source: '/api/sims/:path*',
        destination: `${ANALYSIS}/api/sims/:path*`,
      },
      {
        source: '/api/rbs/:path*',
        destination: `${ANALYSIS}/api/rbs/:path*`,
      },
      {
        source: '/api/naa/:path*',
        destination: `${ANALYSIS}/api/naa/:path*`,
      },
      {
        source: '/api/etch/:path*',
        destination: `${ANALYSIS}/api/etch/:path*`,
      },
      {
        source: '/api/xps/:path*',
        destination: `${ANALYSIS}/api/xps/:path*`,
      },
      {
        source: '/api/xrf/:path*',
        destination: `${ANALYSIS}/api/xrf/:path*`,
      },
      {
        source: '/api/simulator/:path*',
        destination: `${ANALYSIS}/api/simulator/:path*`,
      },
      // Other services (Port 8003)
      // Ion-implant + RTP REST → process_control (8003). The components send a
      // Bearer header so proxy-relative works; their telemetry WebSocket
      // (/api/ion|rtp/stream/{id}) connects DIRECTLY to ws://localhost:8003
      // because Next rewrites can't proxy WebSocket upgrades.
      {
        source: '/api/ion/:path*',
        destination: `${PC}/api/ion/:path*`,
      },
      {
        source: '/api/rtp/:path*',
        destination: `${PC}/api/rtp/:path*`,
      },
      // Cross-cutting job orchestration → process_control (8003). The Batch Job
      // Manager lists/cancels real orchestrator jobs (ion/rtp/etc.). The list
      // route is mounted at exactly /api/jobs (no trailing slash), so the
      // slashless source maps straight through; item routes use /api/jobs/{id}.
      {
        source: '/api/jobs',
        destination: `${PC}/api/jobs`,
      },
      {
        source: '/api/jobs/:path*',
        destination: `${PC}/api/jobs/:path*`,
      },
      {
        source: '/api/v1/instruments/:path*',
        destination: `${PC}/api/v1/instruments/:path*`,
      },
      {
        source: '/api/v1/equipment/:path*',
        destination: `${PC}/api/v1/equipment/:path*`,
      },
      {
        source: '/api/v1/safety/:path*',
        destination: `${PC}/api/v1/safety/:path*`,
      },
      // LIMS Service (Port 8002). The frontend calls /api/v1/lims/* but
      // the LIMS service exposes routes at /api/* (no v1, no lims
      // prefix). Path-remap so /api/v1/lims/samples → /api/samples.
      //
      // Coverage caveat: /api/v1/lims/eln/entries (frontend) does NOT
      // map cleanly to LIMS's /api/eln/* (no /entries sub-path on the
      // backend). That's a frontend-vs-backend API-shape mismatch
      // beyond what a rewrite can fix; reconciling needs a backend
      // alias or a frontend client-code change. Tracked as follow-up.
      // Collection roots: map the SLASHLESS frontend path straight to the
      // backend's canonical slash path, so there's no redirect hop. The
      // backend's @router.get("/") 307-redirects /api/sops → /api/sops/ with an
      // ABSOLUTE cross-origin Location the browser can't follow (auth stripped +
      // CORS). These explicit rules must come BEFORE the generic lims rule
      // below (Next uses first-match) so list/create never 307.
      {
        source: '/api/v1/lims/samples',
        destination: `${LIMS}/api/samples/`,
      },
      {
        source: '/api/v1/lims/sops',
        destination: `${LIMS}/api/sops/`,
      },
      {
        source: '/api/v1/lims/eln',
        destination: `${LIMS}/api/eln/`,
      },
      {
        source: '/api/v1/lims/users',
        destination: `${LIMS}/api/users/`,
      },
      {
        source: '/api/v1/lims/signatures',
        destination: `${LIMS}/api/signatures/`,
      },
      {
        source: '/api/v1/lims/custody',
        destination: `${LIMS}/api/custody/`,
      },
      // Everything else under /api/v1/lims/* (item paths like /samples/{id},
      // /eln/{id}/sign) — the backend item routes are slashless, so a direct
      // pass-through works.
      {
        source: '/api/v1/lims/:path*',
        destination: `${LIMS}/api/:path*`,
      },
      {
        source: '/api/v1/implant/:path*',
        destination: `${PC}/api/v1/implant/:path*`,
      },
      {
        source: '/api/v1/rtp/:path*',
        destination: `${PC}/api/v1/rtp/:path*`,
      },
      {
        source: '/api/v1/spc/:path*',
        destination: `${PC}/api/v1/spc/:path*`,
      },
      // The ANALYSIS unified-SPC service (process-capability over diffusion/cvd/
      // oxidation — services/analysis/app/routers/spc.py) is a SEPARATE backend
      // from the process_control SPC above. It's exposed under a distinct path
      // so the two don't collide; lib/api/spc.ts (SPCMES) uses this one.
      {
        source: '/api/v1/analysis-spc/:path*',
        destination: `${ANALYSIS}/api/v1/analysis-spc/:path*`,
      },
      {
        source: '/api/v1/vm/:path*',
        destination: `${PC}/api/v1/vm/:path*`,
      },
    ];
  },
}

module.exports = nextConfig
