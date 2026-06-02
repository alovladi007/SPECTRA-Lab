import { AlertTriangle } from 'lucide-react'

/**
 * Honest "this surface is not backed by live data yet" banner.
 *
 * Part of the Phase 3 frontend-wiring rule: a page that still renders mock /
 * placeholder data must say so visibly rather than masquerading as live. Pass a
 * specific `message` describing the real state (no backend yet vs. backend
 * exists but page not wired). Defaults to a generic backend-pending note.
 */
export function DemoBanner({ message }: { message?: string }) {
  return (
    <div
      role="status"
      className="flex items-start gap-3 rounded-lg border border-amber-300 bg-amber-50 px-4 py-3 text-amber-900"
    >
      <AlertTriangle className="mt-0.5 h-5 w-5 flex-shrink-0 text-amber-500" />
      <div className="text-sm">
        <span className="font-semibold">Demo data.</span>{' '}
        {message ??
          'This page is not yet wired to a real backend; the content below is illustrative only.'}
      </div>
    </div>
  )
}

export default DemoBanner
