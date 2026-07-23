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
  // API proxying moved to RUNTIME route handlers (Definition-of-DONE fix):
  // src/app/api/[...path]/route.ts + src/app/healthz/[service]/route.ts with
  // the mapping in src/lib/proxy-map.ts. Build-time rewrites serialized the
  // *_INTERNAL_URL env defaults into the standalone bundle, so the production
  // image ignored the compose/k8s env and dialed localhost inside its own
  // container. Route handlers read the env at request time; the mapping table
  // that used to live here moved verbatim to proxy-map.ts.
}

module.exports = nextConfig
