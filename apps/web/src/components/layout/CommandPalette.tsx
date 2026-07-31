'use client'

/**
 * Global search command palette (Phase 6.1).
 *
 * Opens on ⌘K / Ctrl+K (or by clicking the header search box), debounces
 * keystrokes into GET /api/v1/lims/search, and renders org-scoped results
 * grouped by entity type. Arrow keys + Enter navigate; Escape closes.
 */

import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { useRouter } from 'next/navigation'
import { Search, Loader2, FlaskConical, BookOpen, FileText, Wrench, ClipboardList, Play } from 'lucide-react'
import { limsAPI, getErrorMessage } from '@/lib/api-client'

export interface GlobalSearchResult {
  type: 'sample' | 'eln' | 'sop' | 'equipment' | 'recipe' | 'run'
  id: string
  title: string
  subtitle?: string | null
  url: string
}

const TYPE_META: Record<GlobalSearchResult['type'], { label: string; icon: React.ComponentType<{ className?: string }> }> = {
  sample: { label: 'Samples', icon: FlaskConical },
  eln: { label: 'ELN entries', icon: BookOpen },
  sop: { label: 'SOPs', icon: FileText },
  equipment: { label: 'Equipment', icon: Wrench },
  recipe: { label: 'Recipes', icon: ClipboardList },
  run: { label: 'Runs', icon: Play },
}

const TYPE_ORDER: GlobalSearchResult['type'][] = ['sample', 'run', 'recipe', 'equipment', 'eln', 'sop']

export function CommandPalette({ open, onClose }: { open: boolean; onClose: () => void }) {
  const router = useRouter()
  const [query, setQuery] = useState('')
  const [results, setResults] = useState<GlobalSearchResult[]>([])
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [activeIndex, setActiveIndex] = useState(0)
  const inputRef = useRef<HTMLInputElement>(null)
  const debounceRef = useRef<ReturnType<typeof setTimeout>>()

  // Flat list in display order, so arrow keys move through what's on screen.
  const ordered = useMemo(
    () => TYPE_ORDER.flatMap(t => results.filter(r => r.type === t)),
    [results]
  )

  useEffect(() => {
    if (open) {
      setQuery('')
      setResults([])
      setError(null)
      setActiveIndex(0)
      // Focus after the dialog paints.
      setTimeout(() => inputRef.current?.focus(), 0)
    }
  }, [open])

  useEffect(() => {
    if (!open) return
    clearTimeout(debounceRef.current)
    const q = query.trim()
    if (q.length < 2) {
      setResults([])
      setLoading(false)
      setError(null)
      return
    }
    setLoading(true)
    debounceRef.current = setTimeout(async () => {
      try {
        const res = await limsAPI.search(q)
        setResults(res.results)
        setError(null)
        setActiveIndex(0)
      } catch (e) {
        setResults([])
        setError(getErrorMessage(e))
      } finally {
        setLoading(false)
      }
    }, 250)
    return () => clearTimeout(debounceRef.current)
  }, [query, open])

  const go = useCallback(
    (r: GlobalSearchResult) => {
      // Push BEFORE closing: onClose unmounts this component, and a push
      // issued during unmount can be dropped by the app router.
      router.push(r.url)
      onClose()
    },
    [onClose, router]
  )

  const onKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'Escape') onClose()
    else if (e.key === 'ArrowDown') {
      e.preventDefault()
      setActiveIndex(i => Math.min(i + 1, ordered.length - 1))
    } else if (e.key === 'ArrowUp') {
      e.preventDefault()
      setActiveIndex(i => Math.max(i - 1, 0))
    } else if (e.key === 'Enter' && ordered[activeIndex]) {
      e.preventDefault()
      go(ordered[activeIndex])
    }
  }

  if (!open) return null

  let flatIndex = -1

  return (
    <div
      className="fixed inset-0 z-[100] flex items-start justify-center pt-[15vh]"
      role="dialog"
      aria-modal="true"
      aria-label="Global search"
    >
      {/* Backdrop as a real button: closes on click, natively keyboard-safe. */}
      <button
        type="button"
        aria-label="Close search"
        tabIndex={-1}
        onClick={onClose}
        className="absolute inset-0 bg-black/40 cursor-default"
      />
      <div className="relative w-full max-w-xl bg-white rounded-xl shadow-2xl border border-gray-200 overflow-hidden">
        <div className="flex items-center gap-3 px-4 py-3 border-b border-gray-200">
          {loading ? (
            <Loader2 className="w-5 h-5 text-gray-400 animate-spin" />
          ) : (
            <Search className="w-5 h-5 text-gray-400" />
          )}
          <input
            ref={inputRef}
            value={query}
            onChange={e => setQuery(e.target.value)}
            onKeyDown={onKeyDown}
            placeholder="Search samples, runs, recipes, equipment, ELN, SOPs…"
            className="flex-1 text-sm outline-none placeholder:text-gray-400"
            data-testid="command-palette-input"
          />
          <kbd className="px-1.5 py-0.5 text-[10px] bg-gray-100 border border-gray-300 rounded text-gray-500">
            esc
          </kbd>
        </div>

        <div className="max-h-[50vh] overflow-y-auto" data-testid="command-palette-results">
          {error && (
            <div className="px-4 py-6 text-center text-sm text-red-600">{error}</div>
          )}
          {!error && query.trim().length >= 2 && !loading && ordered.length === 0 && (
            <div className="px-4 py-6 text-center text-sm text-gray-500">
              No matches for “{query.trim()}”
            </div>
          )}
          {!error && query.trim().length < 2 && (
            <div className="px-4 py-6 text-center text-sm text-gray-400">
              Type at least 2 characters to search your organization
            </div>
          )}
          {TYPE_ORDER.map(t => {
            const group = results.filter(r => r.type === t)
            if (group.length === 0) return null
            const { label, icon: Icon } = TYPE_META[t]
            return (
              <div key={t}>
                <div className="px-4 pt-3 pb-1 text-[11px] font-semibold uppercase tracking-wide text-gray-400">
                  {label}
                </div>
                {group.map(r => {
                  flatIndex += 1
                  const idx = flatIndex
                  return (
                    <button
                      key={`${r.type}-${r.id}`}
                      onClick={() => go(r)}
                      onMouseEnter={() => setActiveIndex(idx)}
                      className={`w-full flex items-center gap-3 px-4 py-2 text-left ${
                        idx === activeIndex ? 'bg-blue-50' : 'hover:bg-gray-50'
                      }`}
                    >
                      <Icon className="w-4 h-4 text-gray-400 flex-shrink-0" />
                      <span className="text-sm text-gray-900 truncate">{r.title}</span>
                      {r.subtitle && (
                        <span className="ml-auto text-xs text-gray-400 truncate max-w-[40%]">
                          {r.subtitle}
                        </span>
                      )}
                    </button>
                  )
                })}
              </div>
            )
          })}
        </div>
      </div>
    </div>
  )
}
