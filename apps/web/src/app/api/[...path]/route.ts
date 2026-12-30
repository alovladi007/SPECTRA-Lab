/**
 * Runtime API proxy (Definition-of-DONE fix — see src/lib/proxy-map.ts).
 *
 * Forwards /api/* to the backing service resolved AT REQUEST TIME from
 * ANALYSIS_INTERNAL_URL / LIMS_INTERNAL_URL / PC_INTERNAL_URL, so the
 * production standalone image is environment-configurable (compose, k8s)
 * instead of baking localhost at build time the way next.config rewrites do.
 */

import { NextRequest } from 'next/server'
import { resolveProxy, serviceBase } from '@/lib/proxy-map'
import { proxyFetch } from '@/lib/proxy-fetch'

export const dynamic = 'force-dynamic'

async function forward(req: NextRequest): Promise<Response> {
  const { pathname, search } = req.nextUrl
  const target = resolveProxy(pathname)
  if (!target) {
    return Response.json({ detail: `No backend route for ${pathname}` }, { status: 404 })
  }

  const url = `${serviceBase(target.service)}${target.destPath}${search}`
  const headers = new Headers(req.headers)
  // Hop-by-hop / host headers must not be forwarded.
  headers.delete('host')
  headers.delete('connection')
  headers.delete('content-length')

  const res = await proxyFetch(url, {
    method: req.method,
    headers,
    body: req.method === 'GET' || req.method === 'HEAD' ? undefined : req.body,
    // @ts-expect-error - duplex is required by undici for streamed bodies
    duplex: 'half',
    redirect: 'manual',
    cache: 'no-store',
  })

  const outHeaders = new Headers(res.headers)
  outHeaders.delete('content-encoding')
  outHeaders.delete('transfer-encoding')
  outHeaders.delete('content-length')
  return new Response(res.body, { status: res.status, headers: outHeaders })
}

export const GET = forward
export const POST = forward
export const PUT = forward
export const PATCH = forward
export const DELETE = forward
export const HEAD = forward
export const OPTIONS = forward
