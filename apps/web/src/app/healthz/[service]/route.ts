/**
 * Runtime health proxy: /healthz/{analysis|lims|process-control} → the
 * service's /health, resolved from env at request time (same rationale as
 * src/app/api/[...path]/route.ts).
 */

import { NextRequest } from 'next/server'
import { resolveProxy, serviceBase } from '@/lib/proxy-map'

export const dynamic = 'force-dynamic'

export async function GET(req: NextRequest): Promise<Response> {
  const target = resolveProxy(req.nextUrl.pathname)
  if (!target) {
    return Response.json({ detail: 'Unknown service' }, { status: 404 })
  }
  try {
    const res = await fetch(`${serviceBase(target.service)}${target.destPath}`, {
      cache: 'no-store',
    })
    return new Response(res.body, { status: res.status })
  } catch {
    return Response.json({ status: 'unreachable' }, { status: 502 })
  }
}
