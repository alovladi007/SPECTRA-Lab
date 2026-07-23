'use client'

/**
 * Shared MES CRUD plumbing for the PVD/CMP manufacturing pages (Phase 6.3).
 *
 * The pages' Add Tool / Create Recipe / New Run buttons were dead. This
 * module gives them one authed fetch layer, a reloadable list hook, and a
 * small schema-driven form dialog so each page only declares its fields.
 */

import React, { useCallback, useEffect, useState } from 'react'
import { Button } from '@/components/ui/button'
import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
  DialogFooter,
} from '@/components/ui/dialog'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { getAccessToken } from '@/lib/api-client'

export async function mesPost<T>(path: string, body: unknown): Promise<T> {
  const res = await fetch(path, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Authorization: `Bearer ${getAccessToken()}`,
    },
    body: JSON.stringify(body),
  })
  if (!res.ok) {
    const detail = await res.json().then(d => d?.detail).catch(() => null)
    throw new Error(detail ? String(detail) : `Request failed (${res.status})`)
  }
  return res.json()
}

export function useAuthedList<T>(path: string): {
  items: T[]
  loading: boolean
  error: string | null
  reload: () => void
} {
  const [items, setItems] = useState<T[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [tick, setTick] = useState(0)

  useEffect(() => {
    let cancelled = false
    setLoading(true)
    setError(null)
    fetch(path, { headers: { Authorization: `Bearer ${getAccessToken()}` } })
      .then(async res => {
        if (!res.ok) throw new Error(`Request failed (${res.status})`)
        return (await res.json()) as T[]
      })
      .then(data => {
        if (!cancelled) setItems(data)
      })
      .catch(err => {
        if (!cancelled) setError(err instanceof Error ? err.message : 'Load failed')
      })
      .finally(() => {
        if (!cancelled) setLoading(false)
      })
    return () => {
      cancelled = true
    }
  }, [path, tick])

  const reload = useCallback(() => setTick(t => t + 1), [])
  return { items, loading, error, reload }
}

export interface MesField {
  name: string
  label: string
  type: 'text' | 'number' | 'datetime-local' | 'select'
  required?: boolean
  placeholder?: string
  /** options for type=select */
  options?: Array<{ value: string; label: string }>
  /** transform the raw string before submit (defaults: number → parseFloat) */
  parse?: (raw: string) => unknown
  /** fires when the field's value changes — for cascading selects */
  onChange?: (raw: string) => void
}

export function MesFormDialog({
  open,
  onClose,
  title,
  fields,
  submitLabel,
  onSubmit,
}: {
  open: boolean
  onClose: () => void
  title: string
  fields: MesField[]
  submitLabel: string
  onSubmit: (values: Record<string, unknown>) => Promise<void>
}) {
  const [values, setValues] = useState<Record<string, string>>({})
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    if (open) {
      setValues({})
      setError(null)
      setBusy(false)
    }
  }, [open])

  const set = (name: string, v: string, field?: MesField) => {
    setValues(prev => ({ ...prev, [name]: v }))
    field?.onChange?.(v)
  }

  const handleSubmit = async () => {
    const missing = fields.filter(f => f.required && !values[f.name]?.trim())
    if (missing.length) {
      setError(`Required: ${missing.map(f => f.label).join(', ')}`)
      return
    }
    const payload: Record<string, unknown> = {}
    for (const f of fields) {
      const raw = values[f.name]?.trim()
      if (raw === undefined || raw === '') continue
      if (f.parse) payload[f.name] = f.parse(raw)
      else if (f.type === 'number') payload[f.name] = Number(raw)
      else payload[f.name] = raw
    }
    setBusy(true)
    setError(null)
    try {
      await onSubmit(payload)
      onClose()
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Request failed')
    } finally {
      setBusy(false)
    }
  }

  return (
    <Dialog open={open} onOpenChange={o => !o && onClose()}>
      <DialogContent className="max-w-md">
        <DialogHeader>
          <DialogTitle>{title}</DialogTitle>
        </DialogHeader>
        <div className="space-y-3 py-2">
          {fields.map(f => (
            <div key={f.name}>
              <Label htmlFor={`mes-${f.name}`} className="text-sm">
                {f.label}
                {f.required && <span className="text-red-500"> *</span>}
              </Label>
              {f.type === 'select' ? (
                <select
                  id={`mes-${f.name}`}
                  value={values[f.name] ?? ''}
                  onChange={e => set(f.name, e.target.value, f)}
                  className="w-full mt-1 px-3 py-2 border border-gray-300 rounded-md text-sm bg-white dark:bg-gray-900 dark:border-gray-700"
                >
                  <option value="">{f.placeholder ?? 'Select…'}</option>
                  {(f.options ?? []).map(o => (
                    <option key={o.value} value={o.value}>
                      {o.label}
                    </option>
                  ))}
                </select>
              ) : (
                <Input
                  id={`mes-${f.name}`}
                  type={f.type}
                  value={values[f.name] ?? ''}
                  placeholder={f.placeholder}
                  onChange={e => set(f.name, e.target.value, f)}
                  className="mt-1"
                />
              )}
            </div>
          ))}
          {error && <p className="text-sm text-red-600">{error}</p>}
        </div>
        <DialogFooter>
          <Button variant="outline" onClick={onClose} disabled={busy}>
            Cancel
          </Button>
          <Button onClick={handleSubmit} disabled={busy} data-testid="mes-dialog-submit">
            {busy ? 'Saving…' : submitLabel}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}
