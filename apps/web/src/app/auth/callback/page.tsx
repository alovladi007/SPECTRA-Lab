'use client'

/**
 * SSO landing page (Phase 6.6).
 *
 * After a successful OIDC login, the LIMS backend's /auth/callback mints
 * the platform's own token pair and redirects here with the tokens in the
 * URL FRAGMENT (never sent to any server). This page stores them in the
 * exact localStorage shape useAuthStore hydrates from, scrubs the hash,
 * and enters the app. Without this page the SSO flow dead-ended: the
 * backend redirected to a route that didn't exist.
 */

import { useEffect, useState } from 'react'
import { useRouter } from 'next/navigation'

function userFromAccessToken(accessToken: string) {
  const payload = JSON.parse(atob(accessToken.split('.')[1]))
  return {
    id: payload.sub,
    email: payload.email,
    name: payload.email?.split('@')[0] ?? 'user',
    role: payload.role,
    organization_id: payload.org ?? payload.org_id,
  }
}

export default function AuthCallbackPage() {
  const router = useRouter()
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    const params = new URLSearchParams(window.location.hash.replace(/^#/, ''))
    const accessToken = params.get('access_token')
    const refreshToken = params.get('refresh_token')

    if (!accessToken || !refreshToken) {
      setError('No tokens in the callback URL — the SSO login did not complete.')
      return
    }

    try {
      const user = userFromAccessToken(accessToken)
      // Same shape useAuthStore persists (STORAGE_KEY_TOKENS/_USER).
      window.localStorage.setItem(
        'auth_tokens',
        JSON.stringify({
          access_token: accessToken,
          refresh_token: refreshToken,
          token_type: 'bearer',
          expires_in: 1800,
        })
      )
      window.localStorage.setItem('auth_user', JSON.stringify(user))
      // Scrub tokens from the address bar / history before navigating.
      window.history.replaceState(null, '', window.location.pathname)
      // Full reload so the auth store hydrates from localStorage.
      window.location.replace('/dashboard')
    } catch {
      setError('The SSO token could not be parsed.')
    }
  }, [router])

  return (
    <div className="min-h-screen flex items-center justify-center bg-gray-50">
      <div className="text-center">
        {error ? (
          <>
            <p className="text-red-600 font-medium">{error}</p>
            <a href="/login" className="mt-4 inline-block text-blue-600 hover:underline">
              Back to sign in
            </a>
          </>
        ) : (
          <>
            <div className="animate-spin rounded-full h-10 w-10 border-b-2 border-indigo-600 mx-auto" />
            <p className="mt-4 text-gray-600">Completing sign-in…</p>
          </>
        )}
      </div>
    </div>
  )
}
