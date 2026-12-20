'use client'
import React from 'react'
import { authHeader } from '@/lib/api-client'
import { Studio } from './Studio'

async function fetcher(url: string, body?: unknown, signal?: AbortSignal) {
  const res = await fetch('/api/v1/research' + url, {
    signal,
    headers: { ...authHeader(), 'Content-Type': 'application/json' },
    method: body ? 'POST' : 'GET',
    body: body ? JSON.stringify(body) : undefined,
  })
  if (!res.ok) {
    if (res.status === 401)
      throw Error('Session expired. Sign in to open the research studio.')
    const payload = await res.json().catch(() => ({}))
    throw Error(
      typeof payload.detail === 'string'
        ? payload.detail
        : 'Research data unavailable (' + res.status + ').',
    )
  }
  return res.json()
}
export default function ResearchPage() {
  return <Studio fetcher={fetcher} />
}
