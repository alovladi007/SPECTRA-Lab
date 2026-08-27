'use client'

/**
 * My Account (Phase 7 — account lifecycle).
 *
 * Personal account page: identity summary from /api/auth/me plus the
 * change-password form (POST /api/auth/change-password). Org-level admin
 * lives in /system/users; this page is strictly the caller's own account.
 */

import { useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { KeyRound, Loader2, MailPlus, MonitorSmartphone, ShieldCheck, UserCircle2, XCircle } from 'lucide-react'
import { authAPI, getErrorMessage } from '@/lib/api-client'
import { Button } from '@/components/ui/button'
import { Card } from '@/components/ui/card'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'

const MIN_LEN = 12

export default function AccountPage() {
  const { data: me, isLoading } = useQuery({
    queryKey: ['auth', 'me'],
    queryFn: authAPI.me,
  })

  const [current, setCurrent] = useState('')
  const [next, setNext] = useState('')
  const [confirm, setConfirm] = useState('')
  const [error, setError] = useState('')
  const [saved, setSaved] = useState(false)
  const [saving, setSaving] = useState(false)

  const submit = async (e: React.FormEvent) => {
    e.preventDefault()
    setError('')
    setSaved(false)
    if (next.length < MIN_LEN) {
      setError(`New password must be at least ${MIN_LEN} characters.`)
      return
    }
    if (next !== confirm) {
      setError('New passwords do not match.')
      return
    }
    setSaving(true)
    try {
      await authAPI.changePassword(current, next)
      setSaved(true)
      setCurrent('')
      setNext('')
      setConfirm('')
    } catch (err) {
      setError(getErrorMessage(err))
    } finally {
      setSaving(false)
    }
  }

  return (
    <div className="p-6 max-w-2xl space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-gray-900 flex items-center gap-2">
          <UserCircle2 className="w-7 h-7 text-gray-500" />
          My Account
        </h1>
        <p className="text-sm text-gray-500 mt-1">
          Your identity and credentials on this SPECTRA-Lab organization
        </p>
      </div>

      <Card className="p-6">
        {isLoading ? (
          <Loader2 className="w-5 h-5 animate-spin text-gray-400" />
        ) : me ? (
          <dl className="grid grid-cols-1 sm:grid-cols-2 gap-4 text-sm">
            <div>
              <dt className="text-gray-500">Name</dt>
              <dd className="font-medium text-gray-900">{me.name}</dd>
            </div>
            <div>
              <dt className="text-gray-500">Email</dt>
              <dd className="font-medium text-gray-900">{me.email}</dd>
            </div>
            <div>
              <dt className="text-gray-500">Role</dt>
              <dd className="font-medium text-gray-900 flex items-center gap-1">
                <ShieldCheck className="w-4 h-4 text-green-600" />
                {me.role}
              </dd>
            </div>
            <div>
              <dt className="text-gray-500">Organization</dt>
              <dd className="font-mono text-xs text-gray-700">{me.organization_id}</dd>
            </div>
          </dl>
        ) : (
          <p className="text-sm text-red-600">Could not load your account.</p>
        )}
      </Card>

      <Card className="p-6">
        <h2 className="text-lg font-semibold text-gray-900 flex items-center gap-2 mb-4">
          <KeyRound className="w-5 h-5 text-gray-500" />
          Change password
        </h2>
        <form onSubmit={submit} className="space-y-4">
          {error && (
            <div className="rounded-md bg-red-50 p-3 text-sm text-red-800" data-testid="pw-error">
              {error}
            </div>
          )}
          {saved && (
            <div className="rounded-md bg-green-50 p-3 text-sm text-green-800" data-testid="pw-saved">
              Password changed.
            </div>
          )}
          <div className="space-y-2">
            <Label htmlFor="current-password">Current password</Label>
            <Input
              id="current-password"
              type="password"
              autoComplete="current-password"
              required
              value={current}
              onChange={(e) => setCurrent(e.target.value)}
              disabled={saving}
            />
          </div>
          <div className="space-y-2">
            <Label htmlFor="new-password">New password (min {MIN_LEN} characters)</Label>
            <Input
              id="new-password"
              type="password"
              autoComplete="new-password"
              required
              minLength={MIN_LEN}
              value={next}
              onChange={(e) => setNext(e.target.value)}
              disabled={saving}
            />
          </div>
          <div className="space-y-2">
            <Label htmlFor="confirm-new-password">Confirm new password</Label>
            <Input
              id="confirm-new-password"
              type="password"
              autoComplete="new-password"
              required
              minLength={MIN_LEN}
              value={confirm}
              onChange={(e) => setConfirm(e.target.value)}
              disabled={saving}
            />
          </div>
          <Button type="submit" disabled={saving}>
            {saving ? 'Saving…' : 'Change password'}
          </Button>
        </form>
      </Card>

      <ChangeEmailCard />
      <SessionsCard />
    </div>
  )
}

function ChangeEmailCard() {
  const [newEmail, setNewEmail] = useState('')
  const [password, setPassword] = useState('')
  const [error, setError] = useState('')
  const [sent, setSent] = useState(false)
  const [saving, setSaving] = useState(false)

  const submit = async (e: React.FormEvent) => {
    e.preventDefault()
    setError('')
    setSaving(true)
    try {
      await authAPI.changeEmail(newEmail, password)
      setSent(true)
    } catch (err) {
      setError(getErrorMessage(err))
    } finally {
      setSaving(false)
    }
  }

  return (
    <Card className="p-6">
      <h2 className="text-lg font-semibold text-gray-900 flex items-center gap-2 mb-4">
        <MailPlus className="w-5 h-5 text-gray-500" />
        Change email
      </h2>
      {sent ? (
        <div className="rounded-md bg-green-50 p-3 text-sm text-green-800" data-testid="email-sent">
          Confirmation sent to <strong>{newEmail}</strong>. The change applies
          once you open the link there (valid 30 minutes). Your current email
          was notified.
        </div>
      ) : (
        <form onSubmit={submit} className="space-y-4">
          {error && (
            <div className="rounded-md bg-red-50 p-3 text-sm text-red-800">{error}</div>
          )}
          <div className="space-y-2">
            <Label htmlFor="new-email">New email</Label>
            <Input
              id="new-email"
              type="email"
              required
              value={newEmail}
              onChange={(e) => setNewEmail(e.target.value)}
              disabled={saving}
            />
          </div>
          <div className="space-y-2">
            <Label htmlFor="email-current-password">Current password</Label>
            <Input
              id="email-current-password"
              type="password"
              autoComplete="current-password"
              required
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              disabled={saving}
            />
          </div>
          <Button type="submit" disabled={saving || !newEmail || !password}>
            {saving ? 'Sending…' : 'Send confirmation'}
          </Button>
        </form>
      )}
    </Card>
  )
}

function SessionsCard() {
  const queryClient = useQueryClient()
  const [error, setError] = useState('')
  const { data: sessions, isLoading } = useQuery({
    queryKey: ['auth', 'sessions'],
    queryFn: authAPI.sessions,
  })
  const revoke = useMutation({
    mutationFn: (id: string) => authAPI.revokeSession(id),
    onSuccess: () => {
      setError('')
      queryClient.invalidateQueries({ queryKey: ['auth', 'sessions'] })
    },
    onError: (err) => setError(getErrorMessage(err)),
  })

  return (
    <Card className="p-6">
      <h2 className="text-lg font-semibold text-gray-900 flex items-center gap-2 mb-1">
        <MonitorSmartphone className="w-5 h-5 text-gray-500" />
        Active sessions
      </h2>
      <p className="text-xs text-gray-500 mb-4">
        Everywhere this account is signed in. Revoking a session signs that
        device out within 15 minutes.
      </p>
      {error && <div className="rounded-md bg-red-50 p-3 text-sm text-red-800 mb-3">{error}</div>}
      {isLoading ? (
        <Loader2 className="w-5 h-5 animate-spin text-gray-400" />
      ) : !sessions || sessions.length === 0 ? (
        <p className="text-sm text-gray-500">No active sessions.</p>
      ) : (
        <ul className="divide-y divide-gray-100" data-testid="sessions-list">
          {sessions.map((s) => (
            <li key={s.id} className="py-3 flex items-center justify-between gap-4">
              <div className="min-w-0">
                <p className="text-sm text-gray-900 truncate">
                  {s.user_agent || 'Unknown device'}
                </p>
                <p className="text-xs text-gray-500">
                  {s.ip_address || 'unknown IP'} · last active{' '}
                  {s.last_seen_at ? new Date(s.last_seen_at).toLocaleString() : 'unknown'} ·
                  expires {new Date(s.expires_at).toLocaleDateString()}
                </p>
              </div>
              <Button
                size="sm"
                variant="outline"
                disabled={revoke.isPending}
                onClick={() => revoke.mutate(s.id)}
                data-testid="revoke-session"
              >
                <XCircle className="w-4 h-4 mr-1" />
                Revoke
              </Button>
            </li>
          ))}
        </ul>
      )}
    </Card>
  )
}
