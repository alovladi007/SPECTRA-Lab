"use client";

/**
 * Confirm-email page (Phase 7c) — terminal page of the email-change flow.
 * The link lands here from the NEW address's inbox; one POST applies the
 * change. Public path (the user may open it in a fresh browser).
 */

import { Suspense, useEffect, useRef, useState } from 'react';
import Link from 'next/link';
import { useSearchParams } from 'next/navigation';

function ConfirmEmailInner() {
  const params = useSearchParams();
  const token = params.get('token') ?? '';
  const [state, setState] = useState<'working' | 'done' | 'error'>('working');
  const fired = useRef(false);

  useEffect(() => {
    if (!token || fired.current) {
      if (!token) setState('error');
      return;
    }
    fired.current = true;
    (async () => {
      try {
        const res = await fetch('/api/v1/lims/auth/confirm-email', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ token }),
        });
        setState(res.ok ? 'done' : 'error');
      } catch {
        setState('error');
      }
    })();
  }, [token]);

  return (
    <div className="min-h-screen flex items-center justify-center bg-gray-50 py-12 px-4">
      <div className="max-w-md w-full space-y-6 text-center">
        <h2 className="text-3xl font-extrabold text-gray-900">Email change</h2>
        {state === 'working' && <p className="text-sm text-gray-600">Confirming…</p>}
        {state === 'done' && (
          <div className="rounded-md bg-green-50 p-4 text-sm text-green-800" data-testid="confirm-done">
            Your sign-in email has been updated. Use the new address from now on.
          </div>
        )}
        {state === 'error' && (
          <div className="rounded-md bg-red-50 p-4 text-sm text-red-800">
            This link is invalid or has expired. Request the change again from
            My Account.
          </div>
        )}
        <p className="text-sm">
          <Link href="/login" className="font-medium text-indigo-600 hover:text-indigo-500">
            Go to sign in
          </Link>
        </p>
      </div>
    </div>
  );
}

export default function ConfirmEmailPage() {
  return (
    <Suspense fallback={null}>
      <ConfirmEmailInner />
    </Suspense>
  );
}
